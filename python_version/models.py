"""三引擎條件波動模型（純 NumPy 實作，零額外深度學習套件依賴）：
1. HierarchicalHuberRidge（分層 Huber-Ridge 穩健線性回歸）
2. HistogramHuberGBDT（8-bin 直方圖梯度提升決策樹）
3. ResidualHuberNN（三種子殘差 Huber 神經網路，含早停與完整 80% 訓練集重訓）
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import COMPANY_ASSETS, COMPANY_GROUP_BY_ASSET
from features import FeatureMeta


# =============================================================================
# 引擎 1：分層 Huber-Ridge（IRLS 穩健線性回歸）
# =============================================================================
class HierarchicalHuberRidge:
    def __init__(
        self,
        factor_lambda: float = 450.0,
        company_lambda: float = 6000.0,
        time_decay: float = 0.55,
        delta: float = 0.65,
        n_iters: int = 8,
    ) -> None:
        self.factor_lambda = factor_lambda
        self.company_lambda = company_lambda
        self.time_decay = time_decay
        self.delta = delta
        self.n_iters = n_iters
        self.coef_: np.ndarray | None = None

    def fit(self, Z: np.ndarray, y_ratio: np.ndarray, schema: list[FeatureMeta]) -> "HierarchicalHuberRidge":
        n, p = Z.shape
        dim = p + 1

        # 分層正則化：核心 33 維給較鬆懲罰 (450)，100 維個股給強收縮 (6000)
        reg_diag = np.zeros(dim, dtype=np.float64)
        for j, meta in enumerate(schema):
            reg_diag[j + 1] = self.factor_lambda if meta.tier == "factor" else self.company_lambda

        # 溫和時間權重：越近期資料比重略高
        base_w = np.exp(-self.time_decay * (1.0 - np.arange(n, dtype=np.float64) / max(1, n - 1)))
        weights = base_w.copy()

        Xa = np.hstack([np.ones((n, 1), dtype=np.float64), Z])
        reg_mat = np.diag(reg_diag)
        coef = np.zeros(dim, dtype=np.float64)

        for _ in range(self.n_iters):
            Xw = Xa * weights[:, None]
            A = Xw.T @ Xa + reg_mat
            b = Xw.T @ y_ratio
            coef = np.linalg.solve(A, b)

            # Huber 穩健權重更新：誤差超過 delta 的黑天鵝日自動降權
            res = np.abs(y_ratio - Xa @ coef)
            weights = base_w * np.where(res <= self.delta, 1.0, self.delta / (res + 1e-12))

        self.coef_ = coef
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None, "請先呼叫 fit() 再進行預測。"
        raw = self.coef_[0] + Z @ self.coef_[1:]
        return np.clip(raw, -0.9, 0.9)

    def top_company_weights(self, company_idx_map: dict[str, int], top_k: int = 15) -> list[dict]:
        assert self.coef_ is not None
        rows = []
        for asset in COMPANY_ASSETS:
            idx = company_idx_map[asset]
            w = float(self.coef_[idx + 1])
            rows.append({
                "company": asset,
                "group": COMPANY_GROUP_BY_ASSET[asset],
                "weight": w,
                "abs_weight": abs(w),
            })
        rows.sort(key=lambda r: r["abs_weight"], reverse=True)
        return rows[:top_k]


# =============================================================================
# 引擎 2：8-bin 直方圖 Huber GBDT（梯度提升決策樹）
# =============================================================================
@dataclass
class _TreeNode:
    leaf: bool
    val: float = 0.0
    feat: int = -1
    thr: float = 0.0
    left: "_TreeNode | None" = None
    right: "_TreeNode | None" = None


class HistogramHuberGBDT:
    def __init__(
        self,
        n_trees: int = 55,
        lr: float = 0.04,
        max_depth: int = 3,
        min_leaf: int = 85,
        n_bins: int = 8,
        delta: float = 0.65,
        l2: float = 60.0,
        col_subsample: float = 0.65,
        seed: int = 77,
    ) -> None:
        self.n_trees = n_trees
        self.lr = lr
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.n_bins = n_bins
        self.delta = delta
        self.l2 = l2
        self.col_subsample = col_subsample
        self.seed = seed
        self.init_pred_: float = 0.0
        self.trees_: list[_TreeNode] = []

    def fit(self, Z_factors: np.ndarray, y_ratio: np.ndarray) -> "HistogramHuberGBDT":
        n, p = Z_factors.shape
        # 先將每個特徵依分位數分裝至 8 個等級（直方圖分桶）
        edges = np.empty((p, self.n_bins - 1), dtype=np.float64)
        bins = np.empty((n, p), dtype=np.int32)
        quantiles = [(b + 1) / self.n_bins for b in range(self.n_bins - 1)]
        for j in range(p):
            col = Z_factors[:, j]
            e = np.quantile(col, quantiles)
            edges[j] = e
            bins[:, j] = np.searchsorted(e, col, side="right")

        self.init_pred_ = float(np.mean(y_ratio))
        preds = np.full(n, self.init_pred_, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        k_sub = max(8, int(p * self.col_subsample))
        all_idxs = np.arange(n, dtype=np.int32)

        def build_node(idxs: np.ndarray, depth: int, cands: np.ndarray, grad: np.ndarray) -> _TreeNode:
            total_n = len(idxs)
            total_g = float(np.sum(grad[idxs]))
            leaf_val = total_g / (total_n + self.l2)
            if depth >= self.max_depth or total_n < 2 * self.min_leaf:
                return _TreeNode(leaf=True, val=leaf_val)

            base_score = (total_g * total_g) / (total_n + self.l2)
            best_gain = 1e-6
            best_feat = -1
            best_thr = 0.0

            g_sub = grad[idxs]
            for j in cands:
                b_sub = bins[idxs, j]
                cnt_hist = np.bincount(b_sub, minlength=self.n_bins)
                sum_hist = np.bincount(b_sub, weights=g_sub, minlength=self.n_bins)
                nl = 0
                gl = 0.0
                for b in range(self.n_bins - 1):
                    nl += int(cnt_hist[b])
                    gl += float(sum_hist[b])
                    nr = total_n - nl
                    if nl < self.min_leaf or nr < self.min_leaf:
                        continue
                    gr = total_g - gl
                    gain = (gl * gl) / (nl + self.l2) + (gr * gr) / (nr + self.l2) - base_score
                    if gain > best_gain:
                        best_gain = gain
                        best_feat = int(j)
                        best_thr = float(edges[j, b])

            if best_feat == -1:
                return _TreeNode(leaf=True, val=leaf_val)

            left_mask = Z_factors[idxs, best_feat] <= best_thr
            left_idxs = idxs[left_mask]
            right_idxs = idxs[~left_mask]
            if len(left_idxs) < self.min_leaf or len(right_idxs) < self.min_leaf:
                return _TreeNode(leaf=True, val=leaf_val)

            return _TreeNode(
                leaf=False,
                feat=best_feat,
                thr=best_thr,
                left=build_node(left_idxs, depth + 1, cands, grad),
                right=build_node(right_idxs, depth + 1, cands, grad),
            )

        self.trees_ = []
        for _ in range(self.n_trees):
            # Huber 截斷殘差梯度，防止極端黑天鵝日把樹帶偏
            grad = np.clip(y_ratio - preds, -self.delta, self.delta)
            cands = rng.choice(p, size=k_sub, replace=False)
            tree = build_node(all_idxs, 0, cands, grad)
            self.trees_.append(tree)
            preds += self.lr * self._predict_single_tree(Z_factors, tree)

        return self

    @staticmethod
    def _predict_single_tree(Z: np.ndarray, root: _TreeNode) -> np.ndarray:
        out = np.empty(len(Z), dtype=np.float64)

        def fill(node: _TreeNode, idxs: np.ndarray) -> None:
            if node.leaf or len(idxs) == 0:
                out[idxs] = node.val
                return
            mask = Z[idxs, node.feat] <= node.thr
            fill(node.left, idxs[mask])
            fill(node.right, idxs[~mask])

        fill(root, np.arange(len(Z), dtype=np.int32))
        return out

    def predict(self, Z_factors: np.ndarray) -> np.ndarray:
        acc = np.full(len(Z_factors), self.init_pred_, dtype=np.float64)
        for tree in self.trees_:
            acc += self.lr * self._predict_single_tree(Z_factors, tree)
        return np.clip(acc, -0.9, 0.9)


# =============================================================================
# 引擎 3：三種子殘差 Huber 神經網路（33 -> 24 ELU -> Dropout -> 12 ELU -> 1 + Skip）
# =============================================================================
def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.exp(np.clip(x, -20.0, 0.0)) - 1.0)


def _elu_grad(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, 1.0, np.exp(np.clip(x, -20.0, 0.0)))


class ResidualHuberNN:
    def __init__(
        self,
        h1: int = 24,
        h2: int = 12,
        dropout: float = 0.25,
        l2_hidden: float = 0.035,
        l2_out: float = 0.015,
        l2_skip: float = 0.05,
        lr: float = 0.0018,
        delta: float = 0.65,
        batch_size: int = 128,
        patience: int = 6,
        seeds: tuple[int, ...] = (101, 211, 307),
    ) -> None:
        self.h1 = h1
        self.h2 = h2
        self.dropout = dropout
        self.l2_hidden = l2_hidden
        self.l2_out = l2_out
        self.l2_skip = l2_skip
        self.lr = lr
        self.delta = delta
        self.batch_size = batch_size
        self.patience = patience
        self.seeds = seeds
        self.models_: list[list[np.ndarray]] = []
        self.y_mean_: float = 0.0
        self.best_epoch_: int = 12

    def _fit_one_seed(
        self,
        Z_tr: np.ndarray,
        yc_tr: np.ndarray,
        Z_va: np.ndarray | None,
        yc_va: np.ndarray | None,
        epochs: int,
        seed: int,
    ) -> tuple[list[np.ndarray], int]:
        n, p = Z_tr.shape
        rng = np.random.default_rng(seed)

        # Glorot Uniform 初始化
        lim1 = np.sqrt(6.0 / (p + self.h1))
        lim2 = np.sqrt(6.0 / (self.h1 + self.h2))
        lim3 = np.sqrt(6.0 / (self.h2 + 1))
        lims = np.sqrt(6.0 / (p + 1))
        W1 = rng.uniform(-lim1, lim1, (p, self.h1))
        b1 = np.zeros(self.h1, dtype=np.float64)
        W2 = rng.uniform(-lim2, lim2, (self.h1, self.h2))
        b2 = np.zeros(self.h2, dtype=np.float64)
        W3 = rng.uniform(-lim3, lim3, (self.h2, 1))
        b3 = np.zeros(1, dtype=np.float64)
        Ws = rng.uniform(-lims, lims, (p, 1))

        params = [W1, b1, W2, b2, W3, b3, Ws]
        m = [np.zeros_like(arr) for arr in params]
        v = [np.zeros_like(arr) for arr in params]
        step = 0

        best_loss = float("inf")
        best_params: list[np.ndarray] | None = None
        best_ep = 1
        stale = 0

        for ep in range(1, epochs + 1):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                batch_idx = order[start : start + self.batch_size]
                xb = Z_tr[batch_idx]
                yb = yc_tr[batch_idx, None]
                bs = len(xb)

                # 前向傳播：深度路徑 + 線性殘差捷徑 (Skip Connection)
                z1 = xb @ W1 + b1
                a1 = _elu(z1)
                mask = (rng.random(a1.shape) >= self.dropout) / (1.0 - self.dropout)
                a1d = a1 * mask
                z2 = a1d @ W2 + b2
                a2 = _elu(z2)
                pred = a2 @ W3 + b3 + xb @ Ws

                # Huber 損失對輸出梯度
                d_out = np.clip(pred - yb, -self.delta, self.delta) / bs

                # 反向傳播 + L2 權重正則化
                gW3 = a2.T @ d_out + 2.0 * self.l2_out * W3
                gb3 = np.sum(d_out, axis=0)
                gWs = xb.T @ d_out + 2.0 * self.l2_skip * Ws

                da2 = d_out @ W3.T
                dz2 = da2 * _elu_grad(z2)
                gW2 = a1d.T @ dz2 + 2.0 * self.l2_hidden * W2
                gb2 = np.sum(dz2, axis=0)

                da1 = (dz2 @ W2.T) * mask
                dz1 = da1 * _elu_grad(z1)
                gW1 = xb.T @ dz1 + 2.0 * self.l2_hidden * W1
                gb1 = np.sum(dz1, axis=0)

                grads = [gW1, gb1, gW2, gb2, gW3, gb3, gWs]
                step += 1
                for k in range(len(params)):
                    m[k] = 0.9 * m[k] + 0.1 * grads[k]
                    v[k] = 0.999 * v[k] + 0.001 * (grads[k] ** 2)
                    mh = m[k] / (1.0 - 0.9 ** step)
                    vh = v[k] / (1.0 - 0.999 ** step)
                    params[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)

            if Z_va is not None and yc_va is not None:
                pv = (_elu(_elu(Z_va @ W1 + b1) @ W2 + b2) @ W3 + b3 + Z_va @ Ws).ravel()
                ae = np.abs(pv - yc_va)
                vloss = float(np.mean(np.where(ae <= self.delta, 0.5 * ae ** 2, self.delta * (ae - 0.5 * self.delta))))
                if vloss < best_loss:
                    best_loss = vloss
                    best_ep = ep
                    stale = 0
                    best_params = [arr.copy() for arr in params]
                else:
                    stale += 1
                    if stale >= self.patience:
                        break

        final_p = best_params if best_params is not None else [arr.copy() for arr in params]
        return final_p, best_ep

    def fit(
        self,
        Z_tr: np.ndarray,
        y_tr: np.ndarray,
        Z_va: np.ndarray | None = None,
        y_va: np.ndarray | None = None,
        epochs: int = 25,
    ) -> "ResidualHuberNN":
        self.y_mean_ = float(np.mean(y_tr))
        yc_tr = y_tr - self.y_mean_
        yc_va = (y_va - self.y_mean_) if y_va is not None else None

        self.models_ = []
        best_eps = []
        for sd in self.seeds:
            p_list, ep = self._fit_one_seed(Z_tr, yc_tr, Z_va, yc_va, epochs, sd)
            self.models_.append(p_list)
            best_eps.append(ep)
        self.best_epoch_ = max(6, int(round(float(np.mean(best_eps)))))
        return self

    def predict(self, Z_factors: np.ndarray) -> np.ndarray:
        acc = np.zeros(len(Z_factors), dtype=np.float64)
        for W1, b1, W2, b2, W3, b3, Ws in self.models_:
            pred = (_elu(_elu(Z_factors @ W1 + b1) @ W2 + b2) @ W3 + b3 + Z_factors @ Ws).ravel()
            acc += pred + self.y_mean_
        return np.clip(acc / max(1, len(self.models_)), -0.9, 0.9)
