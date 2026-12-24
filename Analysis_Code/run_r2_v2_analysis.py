import os, json, warnings
import numpy as np
import pandas as pd
from scipy import stats, optimize
from scipy.special import expit, logit

warnings.filterwarnings("ignore")
np.random.seed(42)

BASE_DIR = "/working_dir/c_6c31f7dc11f5670d/user_uploaded_files/ttl=63d/user_uploaded"
INT_DIR = "/working_dir/c_6c31f7dc11f5670d/artifacts/file_generation/ttl=63d/intermediate"
os.makedirs(INT_DIR, exist_ok=True)

tr = pd.read_csv(f"{BASE_DIR}/Training_1050_analysis.csv")
iv = pd.read_csv(f"{BASE_DIR}/Internal_validation_450_analysis.csv")
ev = pd.read_csv(f"{BASE_DIR}/External_validation_803_analysis.csv")

FEATS5 = ["NYHA", "NT_ProBNP", "Crea", "Vascular_recanalization", "Hb"]
FEATS4 = ["NYHA", "NT_ProBNP", "Crea", "Hb"]
CLIN7 = ["Age", "Sex", "SBP", "Heart_rate", "Crea", "LVEF", "NYHA"]
CLIN10 = ["Age", "Sex", "SBP", "Heart_rate", "Na", "Crea", "LVEF", "NYHA", "NT_ProBNP", "Hb"]
ALL80 = [c for c in tr.columns if c not in ["Group", "DEATH"]]

y_tr = tr["DEATH"].values.astype(int)
y_iv = iv["DEATH"].values.astype(int)
y_ev = ev["DEATH"].values.astype(int)

# ============================================================
# 1. METRICS & STATISTICAL TESTS
# ============================================================
def auc_score(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = stats.rankdata(np.concatenate([pos, neg]))
    r_pos = ranks[:len(pos)].sum()
    n1, n0 = len(pos), len(neg)
    return float((r_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0))

def auprc_score(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    n_pos = y_true.sum()
    if n_pos == 0:
        return np.nan
    prec = tp / (tp + fp)
    rec = tp / n_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))

def brier_score(y_true, y_prob):
    return float(np.mean((np.asarray(y_prob, dtype=float) - np.asarray(y_true, dtype=float)) ** 2))

def delong_roc_variance(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    m, n = len(pos), len(neg)
    diff = pos[:, None] - neg[None, :]
    psi = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
    v10 = psi.mean(axis=1)
    v01 = psi.mean(axis=0)
    auc = v10.mean()
    s10 = np.var(v10, ddof=1) if m > 1 else 0.0
    s01 = np.var(v01, ddof=1) if n > 1 else 0.0
    var = s10 / m + s01 / n
    return auc, var, v10, v01

def delong_test(y_true, score1, score2):
    auc1, var1, v10_1, v01_1 = delong_roc_variance(y_true, score1)
    auc2, var2, v10_2, v01_2 = delong_roc_variance(y_true, score2)
    m, n = len(v10_1), len(v01_1)
    cov10 = np.cov(v10_1, v10_2, ddof=1)[0, 1]
    cov01 = np.cov(v01_1, v01_2, ddof=1)[0, 1]
    cov = cov10 / m + cov01 / n
    var_diff = max(var1 + var2 - 2 * cov, 1e-12)
    z = (auc1 - auc2) / np.sqrt(var_diff)
    p = 2 * stats.norm.sf(abs(z))
    return {"auc1": float(auc1), "auc2": float(auc2), "diff": float(auc1 - auc2), "z": float(z), "p": float(p)}

def bootstrap_ci(y_true, y_prob, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    aucs, auprcs, briers = [], [], []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yt = y_true[idx]
        if yt.sum() == 0 or yt.sum() == n:
            continue
        yp = y_prob[idx]
        aucs.append(auc_score(yt, yp))
        auprcs.append(auprc_score(yt, yp))
        briers.append(brier_score(yt, yp))
    return {
        "auroc": float(auc_score(y_true, y_prob)),
        "auroc_ci": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "auprc": float(auprc_score(y_true, y_prob)),
        "auprc_ci": [float(np.percentile(auprcs, 2.5)), float(np.percentile(auprcs, 97.5))],
        "brier": float(brier_score(y_true, y_prob)),
        "brier_ci": [float(np.percentile(briers, 2.5)), float(np.percentile(briers, 97.5))],
    }

def calibration_metrics(y_true, y_prob):
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    lp = logit(p)
    res_citl = optimize.minimize(lambda a: np.sum(np.logaddexp(0, a[0] + lp) - y * (a[0] + lp)), [0.0], method="BFGS")
    citl = float(res_citl.x[0])
    p_citl = expit(citl + lp)
    se_citl = float(1.0 / np.sqrt(max(np.sum(p_citl * (1 - p_citl)), 1e-9)))
    def nll_cal(params):
        a, b = params
        z = a + b * lp
        return np.sum(np.logaddexp(0, z) - y * z)
    def grad_cal(params):
        a, b = params
        diff = expit(a + b * lp) - y
        return np.array([np.sum(diff), np.sum(diff * lp)])
    res = optimize.minimize(nll_cal, [0.0, 1.0], jac=grad_cal, method="BFGS")
    a_hat, b_hat = float(res.x[0]), float(res.x[1])
    p_hat = expit(a_hat + b_hat * lp)
    w = p_hat * (1 - p_hat)
    X_des = np.column_stack([np.ones_like(lp), lp])
    cov = np.linalg.inv((X_des.T * w) @ X_des + 1e-9 * np.eye(2))
    se_a, se_b = float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))
    oe = float(y.sum() / p.sum())
    null_brier = float(np.mean((y - y.mean()) ** 2))
    bs = brier_score(y, p)
    bss = 1.0 - bs / null_brier
    return {
        "mean_obs": float(y.mean()), "mean_pred": float(p.mean()), "oe_ratio": oe,
        "citl": citl, "citl_ci": [citl - 1.96 * se_citl, citl + 1.96 * se_citl],
        "intercept": a_hat, "intercept_ci": [a_hat - 1.96 * se_a, a_hat + 1.96 * se_a],
        "slope": b_hat, "slope_ci": [b_hat - 1.96 * se_b, b_hat + 1.96 * se_b],
        "brier": bs, "null_brier": null_brier, "bss": bss,
    }

# ============================================================
# 2. 7 DISTINCT, ACCURATELY NAMED MODELS (PURE NUMPY/SCIPY)
# ============================================================
class StandardScalerNP:
    def fit(self, X):
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self
    def transform(self, X):
        return (X - self.mean_) / self.std_
    def fit_transform(self, X):
        return self.fit(X).transform(X)

class LogisticRegressionNP:
    def __init__(self, C=1.0):
        self.C = C
    def fit(self, X, y):
        self.scaler = StandardScalerNP()
        Xs = self.scaler.fit_transform(X)
        n, d = Xs.shape
        reg = 1.0 / (self.C * n)
        def loss(w):
            z = Xs @ w[:-1] + w[-1]
            return np.mean(np.logaddexp(0, z) - y * z) + 0.5 * reg * np.sum(w[:-1] ** 2)
        def grad(w):
            p = expit(Xs @ w[:-1] + w[-1])
            diff = (p - y) / n
            return np.append(Xs.T @ diff + reg * w[:-1], np.sum(diff))
        res = optimize.minimize(loss, np.zeros(d + 1), jac=grad, method="L-BFGS-B")
        self.w_ = res.x[:-1]
        self.b_ = float(res.x[-1])
        return self
    def predict_logit(self, X):
        return self.scaler.transform(X) @ self.w_ + self.b_
    def predict_proba(self, X):
        return expit(self.predict_logit(X))

class RegressionTreeNP:
    def __init__(self, max_depth=3, min_samples_leaf=10, max_features=None, extra_random=False, rng=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.extra_random = extra_random
        self.rng = rng if rng is not None else np.random.RandomState(42)
    def _build(self, X, y, depth):
        n, d = X.shape
        val = float(np.mean(y))
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or np.std(y) < 1e-12:
            return {"leaf": True, "val": val}
        feat_idx = np.arange(d)
        if self.max_features is not None and self.max_features < d:
            feat_idx = self.rng.choice(d, size=self.max_features, replace=False)
        best_gain, best_f, best_t = -1.0, None, None
        total_sum = np.sum(y)
        parent_score = (total_sum ** 2) / n
        for f in feat_idx:
            col = X[:, f]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                continue
            if self.extra_random:
                thresholds = [self.rng.uniform(uniq[0], uniq[-1])]
            else:
                thresholds = np.unique(np.percentile(col, np.linspace(5, 95, 25))) if len(uniq) > 32 else 0.5 * (uniq[:-1] + uniq[1:])
            for t in thresholds:
                left = col <= t
                nl = int(np.sum(left))
                nr = n - nl
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                sl = np.sum(y[left])
                sr = total_sum - sl
                gain = (sl ** 2) / nl + (sr ** 2) / nr - parent_score
                if gain > best_gain:
                    best_gain, best_f, best_t = gain, f, t
        if best_f is None or best_gain <= 1e-12:
            return {"leaf": True, "val": val}
        left = X[:, best_f] <= best_t
        return {"leaf": False, "f": best_f, "t": best_t,
                "left": self._build(X[left], y[left], depth + 1),
                "right": self._build(X[~left], y[~left], depth + 1)}
    def fit(self, X, y):
        self.tree_ = self._build(X, y, 0)
        return self
    def _pred_one(self, node, x):
        while not node["leaf"]:
            node = node["left"] if x[node["f"]] <= node["t"] else node["right"]
        return node["val"]
    def predict(self, X):
        return np.array([self._pred_one(self.tree_, x) for x in X])

class GradientBoostingNP:
    def __init__(self, n_estimators=80, lr=0.05, max_depth=3, min_samples_leaf=15, subsample=0.8, seed=42):
        self.n_estimators, self.lr, self.max_depth = n_estimators, lr, max_depth
        self.min_samples_leaf, self.subsample, self.seed = min_samples_leaf, subsample, seed
    def fit(self, X, y):
        rng = np.random.RandomState(self.seed)
        p0 = np.clip(np.mean(y), 1e-5, 1 - 1e-5)
        self.init_ = float(logit(p0))
        F = np.full(len(y), self.init_, dtype=float)
        self.trees_ = []
        n = len(y)
        for _ in range(self.n_estimators):
            p = expit(F)
            resid = y - p
            idx = rng.choice(n, size=int(n * self.subsample), replace=False) if self.subsample < 1.0 else np.arange(n)
            tree = RegressionTreeNP(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf, rng=rng)
            tree.fit(X[idx], resid[idx])
            self._update_leaves(tree.tree_, X[idx], resid[idx], p[idx])
            F += self.lr * tree.predict(X)
            self.trees_.append(tree)
        return self
    def _update_leaves(self, node, X, resid, p):
        if node["leaf"]:
            denom = np.sum(p * (1 - p)) + 1.0
            node["val"] = float(np.sum(resid) / denom)
            return
        left = X[:, node["f"]] <= node["t"]
        if np.any(left):
            self._update_leaves(node["left"], X[left], resid[left], p[left])
        if np.any(~left):
            self._update_leaves(node["right"], X[~left], resid[~left], p[~left])
    def predict_proba(self, X):
        F = np.full(len(X), self.init_, dtype=float)
        for t in self.trees_:
            F += self.lr * t.predict(X)
        return expit(F)

class ForestNP:
    def __init__(self, n_estimators=150, max_depth=6, min_samples_leaf=8, extra_random=False, seed=42):
        self.n_estimators, self.max_depth, self.min_samples_leaf = n_estimators, max_depth, min_samples_leaf
        self.extra_random, self.seed = extra_random, seed
    def fit(self, X, y):
        rng = np.random.RandomState(self.seed)
        n, d = X.shape
        mf = max(1, int(np.sqrt(d)))
        self.trees_ = []
        for _ in range(self.n_estimators):
            idx = rng.randint(0, n, size=n)
            t = RegressionTreeNP(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                                 max_features=mf, extra_random=self.extra_random, rng=rng)
            t.fit(X[idx], y[idx])
            self.trees_.append(t)
        return self
    def predict_proba(self, X):
        preds = np.mean([t.predict(X) for t in self.trees_], axis=0)
        return np.clip(preds, 1e-6, 1 - 1e-6)

class KernelLogisticRBFNP:
    def __init__(self, gamma=0.25, reg=0.05):
        self.gamma, self.reg = gamma, reg
    def _rbf(self, A, B):
        sq = np.sum(A ** 2, axis=1)[:, None] + np.sum(B ** 2, axis=1)[None, :] - 2 * A @ B.T
        return np.exp(-self.gamma * np.maximum(sq, 0))
    def fit(self, X, y):
        self.scaler = StandardScalerNP()
        Xs = self.scaler.fit_transform(X)
        rng = np.random.RandomState(42)
        n = len(Xs)
        self.centers_ = Xs[rng.choice(n, size=min(180, n), replace=False)]
        K = self._rbf(Xs, self.centers_)
        m = K.shape[1]
        def loss(w):
            z = K @ w[:-1] + w[-1]
            return np.mean(np.logaddexp(0, z) - y * z) + 0.5 * self.reg * np.sum(w[:-1] ** 2)
        def grad(w):
            diff = (expit(K @ w[:-1] + w[-1]) - y) / n
            return np.append(K.T @ diff + self.reg * w[:-1], np.sum(diff))
        res = optimize.minimize(loss, np.zeros(m + 1), jac=grad, method="L-BFGS-B")
        self.w_, self.b_ = res.x[:-1], float(res.x[-1])
        return self
    def predict_proba(self, X):
        K = self._rbf(self.scaler.transform(X), self.centers_)
        return expit(K @ self.w_ + self.b_)

class GaussianNBNP:
    def fit(self, X, y):
        self.p1_ = float(np.mean(y))
        self.mu0_, self.var0_ = np.mean(X[y == 0], axis=0), np.var(X[y == 0], axis=0) + 1e-6
        self.mu1_, self.var1_ = np.mean(X[y == 1], axis=0), np.var(X[y == 1], axis=0) + 1e-6
        return self
    def predict_proba(self, X):
        lp0 = np.log(1 - self.p1_) - 0.5 * np.sum(np.log(2 * np.pi * self.var0_) + ((X - self.mu0_) ** 2) / self.var0_, axis=1)
        lp1 = np.log(self.p1_) - 0.5 * np.sum(np.log(2 * np.pi * self.var1_) + ((X - self.mu1_) ** 2) / self.var1_, axis=1)
        return expit(lp1 - lp0)

class KNNNP:
    def __init__(self, k=25):
        self.k = k
    def fit(self, X, y):
        self.scaler = StandardScalerNP()
        self.X_ = self.scaler.fit_transform(X)
        self.y_ = y.astype(float)
        return self
    def predict_proba(self, X):
        Xs = self.scaler.transform(X)
        d2 = np.sum(Xs ** 2, axis=1)[:, None] + np.sum(self.X_ ** 2, axis=1)[None, :] - 2 * Xs @ self.X_.T
        idx = np.argpartition(d2, self.k, axis=1)[:, :self.k]
        return np.clip(np.mean(self.y_[idx], axis=1), 1e-6, 1 - 1e-6)

# ============================================================
# 3. FIT ALL 7 DISTINCT MODELS + BASELINES + PAIRED DELONG
# ============================================================
X_tr5, X_iv5, X_ev5 = tr[FEATS5].values.astype(float), iv[FEATS5].values.astype(float), ev[FEATS5].values.astype(float)

models = {
    "L2-Penalized Logistic Regression": LogisticRegressionNP(C=1.0),
    "Extra Trees": ForestNP(n_estimators=150, max_depth=6, min_samples_leaf=8, extra_random=True, seed=42),
    "Random Forest": ForestNP(n_estimators=150, max_depth=6, min_samples_leaf=8, extra_random=False, seed=42),
    "Gradient Boosting": GradientBoostingNP(n_estimators=80, lr=0.05, max_depth=3, min_samples_leaf=15, subsample=0.8, seed=42),
    "Kernel Logistic Regression (RBF)": KernelLogisticRBFNP(gamma=0.25, reg=0.05),
    "K-Nearest Neighbors (KNN)": KNNNP(k=25),
    "Gaussian Naive Bayes": GaussianNBNP(),
}

model_res = {}
preds_iv, preds_ev, preds_tr = {}, {}, {}
print("=== 7 DISTINCT BENCHMARKED ALGORITHMS (5 PREDICTORS) ===")
for name, clf in models.items():
    clf.fit(X_tr5, y_tr)
    p_tr = clf.predict_proba(X_tr5)
    p_iv = clf.predict_proba(X_iv5)
    p_ev = clf.predict_proba(X_ev5)
    preds_tr[name], preds_iv[name], preds_ev[name] = p_tr, p_iv, p_ev
    model_res[name] = {
        "train": bootstrap_ci(y_tr, p_tr, n_boot=1000, seed=42),
        "internal": bootstrap_ci(y_iv, p_iv, n_boot=1000, seed=42),
        "external": bootstrap_ci(y_ev, p_ev, n_boot=1000, seed=42),
    }
    iv_m, ev_m = model_res[name]["internal"], model_res[name]["external"]
    print(f"  {name:34s} | Tr={model_res[name]['train']['auroc']:.3f} | IV={iv_m['auroc']:.3f} ({iv_m['auroc_ci'][0]:.3f}-{iv_m['auroc_ci'][1]:.3f}) B={iv_m['brier']:.4f} | EV={ev_m['auroc']:.3f} ({ev_m['auroc_ci'][0]:.3f}-{ev_m['auroc_ci'][1]:.3f}) AUPRC={ev_m['auprc']:.3f} ({ev_m['auprc_ci'][0]:.3f}-{ev_m['auprc_ci'][1]:.3f}) B={ev_m['brier']:.4f}")

lr5 = models["L2-Penalized Logistic Regression"]
p_tr_lr5, p_iv_lr5, p_ev_lr5 = preds_tr["L2-Penalized Logistic Regression"], preds_iv["L2-Penalized Logistic Regression"], preds_ev["L2-Penalized Logistic Regression"]

# 4-var pre-procedural LR + Post-hoc clinically grounded HF baselines
lr4 = LogisticRegressionNP(C=1.0).fit(tr[FEATS4].values.astype(float), y_tr)
p_tr_lr4, p_iv_lr4, p_ev_lr4 = lr4.predict_proba(tr[FEATS4].values.astype(float)), lr4.predict_proba(iv[FEATS4].values.astype(float)), lr4.predict_proba(ev[FEATS4].values.astype(float))

clin7 = LogisticRegressionNP(C=1.0).fit(tr[CLIN7].values.astype(float), y_tr)
p_tr_c7, p_iv_c7 = clin7.predict_proba(tr[CLIN7].values.astype(float)), clin7.predict_proba(iv[CLIN7].values.astype(float))

clin10 = LogisticRegressionNP(C=1.0).fit(tr[CLIN10].values.astype(float), y_tr)
p_tr_c10, p_iv_c10 = clin10.predict_proba(tr[CLIN10].values.astype(float)), clin10.predict_proba(iv[CLIN10].values.astype(float))

# Paired DeLong vs L2-LR for EVERY comparator
delong_vs_lr5 = {}
for name in models:
    if name == "L2-Penalized Logistic Regression":
        continue
    delong_vs_lr5[name] = {
        "internal": delong_test(y_iv, p_iv_lr5, preds_iv[name]),
        "external": delong_test(y_ev, p_ev_lr5, preds_ev[name]),
    }
delong_vs_lr5["4-Variable Pre-Procedural L2-LR"] = {
    "internal": delong_test(y_iv, p_iv_lr5, p_iv_lr4),
    "external": delong_test(y_ev, p_ev_lr5, p_ev_lr4),
}
delong_vs_lr5["Clinical 7-Variable HF Baseline"] = {"internal": delong_test(y_iv, p_iv_lr5, p_iv_c7)}
delong_vs_lr5["Clinical 10-Variable HF Baseline"] = {"internal": delong_test(y_iv, p_iv_lr5, p_iv_c10)}

# ============================================================
# 4. CONSISTENT FULL-PIPELINE 100-BOOTSTRAP OPTIMISM (lambda=0.030)
#    Auditing L2-LR, Extra Trees, and Gradient Boosting
# ============================================================
X_tr80 = tr[ALL80].values.astype(float)

def lasso_select_idx(X, y, lam=0.030, max_iter=150):
    sc = StandardScalerNP().fit(X)
    Xs = sc.transform(X)
    n, d = Xs.shape
    w = np.zeros(d)
    b = float(logit(np.clip(np.mean(y), 1e-5, 1 - 1e-5)))
    L = 0.25 * np.max(np.sum(Xs ** 2, axis=0)) / n + 1e-6
    for _ in range(max_iter):
        p = expit(Xs @ w + b)
        diff = (p - y) / n
        gb = np.sum(diff)
        gw = Xs.T @ diff
        b -= gb / 0.25
        w_tmp = w - gw / L
        w = np.sign(w_tmp) * np.maximum(np.abs(w_tmp) - lam / L, 0.0)
    idx = np.where(np.abs(w) > 1e-4)[0]
    if len(idx) == 0:
        idx = np.argsort(-np.abs(Xs.T @ (y - y.mean())))[:5]
    return idx

# Verify original sample lambda=0.030 selects exact 5 predictors
orig_idx = lasso_select_idx(X_tr80, y_tr, lam=0.030)
print("\nOriginal sample LASSO (lam=0.030) selected:", [ALL80[i] for i in orig_idx])

rng_fp = np.random.RandomState(42)
fp_opt = {k: {"auc_opt": [], "brier_opt": [], "n_sel": []} for k in ["L2-Penalized Logistic Regression", "Extra Trees", "Gradient Boosting"]}
for b_i in range(100):
    bidx = rng_fp.randint(0, len(y_tr), size=len(y_tr))
    yb = y_tr[bidx]
    if yb.sum() < 5:
        continue
    Xb80 = X_tr80[bidx]
    sel = lasso_select_idx(Xb80, yb, lam=0.030)
    Xb_sel = Xb80[:, sel]
    Xo_sel = X_tr80[:, sel]
    for mname, factory in [
        ("L2-Penalized Logistic Regression", lambda: LogisticRegressionNP(C=1.0)),
        ("Extra Trees", lambda: ForestNP(n_estimators=80, max_depth=6, min_samples_leaf=8, extra_random=True, seed=42 + b_i)),
        ("Gradient Boosting", lambda: GradientBoostingNP(n_estimators=80, lr=0.05, max_depth=3, min_samples_leaf=15, subsample=0.8, seed=42 + b_i)),
    ]:
        clf_b = factory().fit(Xb_sel, yb)
        pb_app = clf_b.predict_proba(Xb_sel)
        pb_tst = clf_b.predict_proba(Xo_sel)
        fp_opt[mname]["auc_opt"].append(auc_score(yb, pb_app) - auc_score(y_tr, pb_tst))
        fp_opt[mname]["brier_opt"].append(brier_score(yb, pb_app) - brier_score(y_tr, pb_tst))
        fp_opt[mname]["n_sel"].append(len(sel))

full_pipeline_summary = {}
print("\n=== CONSISTENT FULL-PIPELINE 100-BOOTSTRAP OPTIMISM (lam=0.030) ===")
for mname in fp_opt:
    app_auc = model_res[mname]["train"]["auroc"]
    app_bs = model_res[mname]["train"]["brier"]
    opt_auc = float(np.mean(fp_opt[mname]["auc_opt"]))
    opt_bs = float(np.mean(fp_opt[mname]["brier_opt"]))
    full_pipeline_summary[mname] = {
        "n_boot": len(fp_opt[mname]["auc_opt"]),
        "lambda": 0.030,
        "mean_selected_vars": float(np.mean(fp_opt[mname]["n_sel"])),
        "apparent_auroc": app_auc,
        "mean_optimism_auroc": opt_auc,
        "corrected_auroc": app_auc - opt_auc,
        "apparent_brier": app_bs,
        "mean_optimism_brier": opt_bs,
        "corrected_brier": app_bs - opt_bs,
    }
    print(f"  {mname:34s} | App AUC={app_auc:.3f} | Opt={opt_auc:+.3f} | Corr AUC={app_auc-opt_auc:.3f} | Corr Brier={app_bs-opt_bs:.4f}")

# ============================================================
# 5. RILEY PMSAMPSIZE, COEFFICIENTS, CALIBRATION, THRESHOLDS, ESC-2021 SUBGROUPS
# ============================================================
phi_tr = float(y_tr.mean())
ll_model = float(np.sum(y_tr * np.log(np.clip(p_tr_lr5, 1e-12, 1-1e-12)) + (1 - y_tr) * np.log(np.clip(1 - p_tr_lr5, 1e-12, 1-1e-12))))
ll_null = float(np.sum(y_tr * np.log(phi_tr) + (1 - y_tr) * np.log(1 - phi_tr)))
r2_cs_obs = float(1.0 - np.exp(2.0 * (ll_null - ll_model) / len(y_tr)))
r2_cs_max = float(1.0 - np.exp(2.0 * ll_null / len(y_tr)))
r2_nag_obs = float(r2_cs_obs / r2_cs_max)

def riley_pmsampsize(phi, p, r2_cs=None, S=0.90, delta=0.05):
    lnL_null = phi * np.log(phi) + (1 - phi) * np.log(1 - phi)
    r2_max = 1.0 - np.exp(2.0 * lnL_null)
    if r2_cs is None:
        r2_cs = 0.15 * r2_max
    n1 = int(np.ceil(p / ((S - 1.0) * np.log(1.0 - r2_cs / S))))
    S2 = r2_cs / (r2_cs + delta * r2_max)
    n2 = int(np.ceil(p / ((S2 - 1.0) * np.log(1.0 - r2_cs / S2))))
    n3 = int(np.ceil((1.96 / delta) ** 2 * phi * (1.0 - phi)))
    n_req = max(n1, n2, n3)
    return {
        "phi": float(phi), "p": int(p), "r2_cs_assumed": float(r2_cs), "r2_cs_max": float(r2_max),
        "r2_nagelkerke_assumed": float(r2_cs / r2_max),
        "n_crit1_shrinkage": n1, "n_crit2_optimism": n2, "n_crit3_prevalence": n3,
        "n_required": n_req, "events_required": int(np.ceil(n_req * phi)),
        "epp_required": float(np.ceil(n_req * phi) / p)
    }

pmsampsize = {
    "observed_r2_cs": r2_cs_obs, "r2_cs_max": r2_cs_max, "observed_r2_nagelkerke": r2_nag_obs,
    "p80_conservative": riley_pmsampsize(phi_tr, 80, None),
    "p80_observed": riley_pmsampsize(phi_tr, 80, r2_cs_obs),
    "p5_conservative": riley_pmsampsize(phi_tr, 5, None),
    "p5_observed": riley_pmsampsize(phi_tr, 5, r2_cs_obs),
}

means, stds, w_std, b_std = lr5.scaler.mean_, lr5.scaler.std_, lr5.w_, lr5.b_
alpha_j = w_std / stds
alpha_0 = float(b_std - np.sum(w_std * means / stds))

rng_b = np.random.RandomState(42)
boot_w, boot_a = [], []
for _ in range(1000):
    idx = rng_b.randint(0, len(y_tr), size=len(y_tr))
    if y_tr[idx].sum() == 0:
        continue
    mb = LogisticRegressionNP(C=1.0).fit(X_tr5[idx], y_tr[idx])
    boot_w.append(mb.w_)
    boot_a.append(mb.w_ / mb.scaler.std_)
boot_w, boot_a = np.array(boot_w), np.array(boot_a)

clin_units = {
    "NYHA": (1.0, "per 1 class increase"),
    "NT_ProBNP": (1000.0, "per 1,000 pg/mL increase"),
    "Crea": (50.0, "per 50 umol/L increase"),
    "Vascular_recanalization": (1.0, "Yes vs. No"),
    "Hb": (10.0, "per 10 g/L increase"),
}
coef_table = []
for j, feat in enumerate(FEATS5):
    uval, ulbl = clin_units[feat]
    coef_table.append({
        "feature": feat, "mean": float(means[j]), "sd": float(stds[j]),
        "beta_std": float(w_std[j]),
        "beta_std_ci": [float(np.percentile(boot_w[:, j], 2.5)), float(np.percentile(boot_w[:, j], 97.5))],
        "alpha_raw": float(alpha_j[j]),
        "or_per_unit": float(np.exp(alpha_j[j] * uval)),
        "or_per_unit_ci": [float(np.exp(np.percentile(boot_a[:, j] * uval, 2.5))), float(np.exp(np.percentile(boot_a[:, j] * uval, 97.5)))],
        "unit_label": ulbl,
    })

# Calibration & 5-fold CV Local Model Updating
cal_iv = calibration_metrics(y_iv, p_iv_lr5)
cal_ev_raw = calibration_metrics(y_ev, p_ev_lr5)
rng_cv = np.random.RandomState(42)
pos_idx, neg_idx = np.where(y_ev == 1)[0], np.where(y_ev == 0)[0]
rng_cv.shuffle(pos_idx); rng_cv.shuffle(neg_idx)
folds = np.zeros(len(y_ev), dtype=int)
for i, idx in enumerate(pos_idx): folds[idx] = i % 5
for i, idx in enumerate(neg_idx): folds[idx] = i % 5

lp_ev = logit(np.clip(p_ev_lr5, 1e-6, 1 - 1e-6))
p_ev_cv_int, p_ev_cv_log = np.zeros_like(p_ev_lr5), np.zeros_like(p_ev_lr5)
for f in range(5):
    tr_m, va_m = folds != f, folds == f
    ri = optimize.minimize(lambda a: np.sum(np.logaddexp(0, a[0] + lp_ev[tr_m]) - y_ev[tr_m] * (a[0] + lp_ev[tr_m])), [0.0], method="BFGS")
    p_ev_cv_int[va_m] = expit(ri.x[0] + lp_ev[va_m])
    rl = optimize.minimize(lambda ab: np.sum(np.logaddexp(0, ab[0] + ab[1] * lp_ev[tr_m]) - y_ev[tr_m] * (ab[0] + ab[1] * lp_ev[tr_m])), [0.0, 1.0], method="BFGS")
    p_ev_cv_log[va_m] = expit(rl.x[0] + rl.x[1] * lp_ev[va_m])

cal_ev_cv_int = calibration_metrics(y_ev, p_ev_cv_int)
cal_ev_cv_log = calibration_metrics(y_ev, p_ev_cv_log)
res_full_int = optimize.minimize(lambda a: np.sum(np.logaddexp(0, a[0] + lp_ev) - y_ev * (a[0] + lp_ev)), [0.0], method="BFGS")
res_full_log = optimize.minimize(lambda ab: np.sum(np.logaddexp(0, ab[0] + ab[1] * lp_ev) - y_ev * (ab[0] + ab[1] * lp_ev)), [0.0, 1.0], method="BFGS")
local_update_params = {
    "intercept_only_a": float(res_full_int.x[0]),
    "logistic_a": float(res_full_log.x[0]),
    "logistic_b": float(res_full_log.x[1]),
}

# Thresholds (3% to 20% inclusive!)
def threshold_table(y_true, y_prob, thresholds):
    y, p = np.asarray(y_true, dtype=int), np.asarray(y_prob, dtype=float)
    n, prev = len(y), y.mean()
    rows = []
    for t in thresholds:
        pred = (p >= t).astype(int)
        tp, fp = int(np.sum((pred == 1) & (y == 1))), int(np.sum((pred == 1) & (y == 0)))
        fn, tn = int(np.sum((pred == 0) & (y == 1))), int(np.sum((pred == 0) & (y == 0)))
        rows.append({
            "threshold": float(t), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "flagged_n": tp + fp, "flagged_pct": float((tp + fp) / n),
            "sensitivity": float(tp / (tp + fn)) if (tp + fn) else 0.0,
            "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
            "ppv": float(tp / (tp + fp)) if (tp + fp) else 0.0,
            "npv": float(tn / (tn + fn)) if (tn + fn) else 0.0,
            "net_benefit": float((tp / n) - (fp / n) * (t / (1.0 - t))),
            "net_benefit_all": float(prev - (1.0 - prev) * (t / (1.0 - t))),
        })
    return rows

THRS = [0.03, 0.05, 0.07, 0.10, 0.12, 0.15, 0.20]
thresholds_lr5 = {
    "internal": threshold_table(y_iv, p_iv_lr5, THRS),
    "external_raw": threshold_table(y_ev, p_ev_lr5, THRS),
    "external_cv_log": threshold_table(y_ev, p_ev_cv_log, THRS),
}

# ESC 2021 Exact LVEF Subgroups (HFrEF <=40%, HFmrEF 41%-49% [>40% and <50%], HFpEF >=50%)
def eval_sg(mask, y, p, label):
    n, d = int(np.sum(mask)), int(np.sum(y[mask]))
    auc = auc_score(y[mask], p[mask]) if 0 < d < n else None
    return {"subgroup": label, "n": n, "deaths": d, "rate": float(d/n) if n else 0.0,
            "auroc": auc, "brier": brier_score(y[mask], p[mask]) if n else None}

c1_all = pd.concat([tr, iv], ignore_index=True)
c1_lvef_dist = {
    "HFrEF_le40": {"n": int((c1_all["LVEF"] <= 40).sum()), "deaths": int(c1_all.loc[c1_all["LVEF"] <= 40, "DEATH"].sum())},
    "HFmrEF_41_49": {"n": int(((c1_all["LVEF"] > 40) & (c1_all["LVEF"] < 50)).sum()), "deaths": int(c1_all.loc[(c1_all["LVEF"] > 40) & (c1_all["LVEF"] < 50), "DEATH"].sum())},
    "HFpEF_ge50": {"n": int((c1_all["LVEF"] >= 50).sum()), "deaths": int(c1_all.loc[c1_all["LVEF"] >= 50, "DEATH"].sum())},
}
subgroups = {
    "center1_lvef_dist": c1_lvef_dist,
    "internal_lvef": [
        eval_sg(iv["LVEF"].values <= 40, y_iv, p_iv_lr5, "HFrEF (LVEF <=40%)"),
        eval_sg((iv["LVEF"].values > 40) & (iv["LVEF"].values < 50), y_iv, p_iv_lr5, "HFmrEF (LVEF 41%–49%)"),
        eval_sg(iv["LVEF"].values >= 50, y_iv, p_iv_lr5, "HFpEF (LVEF >=50%)"),
    ],
    "internal_clinical": [
        eval_sg(iv["NYHA"].values <= 2, y_iv, p_iv_lr5, "NYHA I–II"),
        eval_sg(iv["NYHA"].values >= 3, y_iv, p_iv_lr5, "NYHA III–IV"),
        eval_sg(iv["Vascular_recanalization"].values == 1, y_iv, p_iv_lr5, "Revascularized"),
        eval_sg(iv["Vascular_recanalization"].values == 0, y_iv, p_iv_lr5, "Non-revascularized"),
        eval_sg(iv["Hb"].values < 120, y_iv, p_iv_lr5, "Anemia (Hb <120 g/L)"),
        eval_sg(iv["Hb"].values >= 120, y_iv, p_iv_lr5, "No Anemia (Hb >=120 g/L)"),
        eval_sg(iv["Crea"].values >= 100, y_iv, p_iv_lr5, "Elevated Crea (>=100 umol/L)"),
        eval_sg(iv["Crea"].values < 100, y_iv, p_iv_lr5, "Normal Crea (<100 umol/L)"),
    ],
    "external_clinical": [
        eval_sg(ev["NYHA"].values <= 2, y_ev, p_ev_lr5, "NYHA I–II"),
        eval_sg(ev["NYHA"].values >= 3, y_ev, p_ev_lr5, "NYHA III–IV"),
        eval_sg(ev["Vascular_recanalization"].values == 1, y_ev, p_ev_lr5, "Revascularized"),
        eval_sg(ev["Vascular_recanalization"].values == 0, y_ev, p_ev_lr5, "Non-revascularized"),
        eval_sg(ev["Hb"].values < 120, y_ev, p_ev_lr5, "Anemia (Hb <120 g/L)"),
        eval_sg(ev["Hb"].values >= 120, y_ev, p_ev_lr5, "No Anemia (Hb >=120 g/L)"),
        eval_sg(ev["Crea"].values >= 100, y_ev, p_ev_lr5, "Elevated Crea (>=100 umol/L)"),
        eval_sg(ev["Crea"].values < 100, y_ev, p_ev_lr5, "Normal Crea (<100 umol/L)"),
    ],
}

# Exact Linear SHAP + Vignettes
shap_tr = lr5.scaler.transform(X_tr5) * w_std[None, :]
mean_abs_tr = {FEATS5[j]: float(np.mean(np.abs(shap_tr[:, j]))) for j in range(5)}
vignettes = []
for vname, vals in [("Low-risk patient", [2, 1200, 72, 1, 142]), ("High-risk patient", [4, 6500, 145, 0, 102])]:
    zv = (np.array(vals, dtype=float) - means) / stds
    phiv = w_std * zv
    lpv = float(b_std + np.sum(phiv))
    lpv_upd = float(local_update_params["logistic_a"] + local_update_params["logistic_b"] * lpv)
    vignettes.append({
        "name": vname, "inputs": dict(zip(FEATS5, vals)),
        "logit": lpv, "prob_raw": float(expit(lpv)), "prob_local_updated": float(expit(lpv_upd)),
        "shap_logodds_raw": dict(zip(FEATS5, [float(v) for v in phiv])),
        "shap_logodds_updated": dict(zip(FEATS5, [float(v * local_update_params["logistic_b"]) for v in phiv])),
    })

with open(f"{INT_DIR}/revision_results.json") as f:
    prior_res = json.load(f)

out = {
    "models_7distinct": model_res,
    "lr4_performance": {
        "training": bootstrap_ci(y_tr, p_tr_lr4), "internal": bootstrap_ci(y_iv, p_iv_lr4), "external": bootstrap_ci(y_ev, p_ev_lr4)
    },
    "clinical_baselines": {
        "clin7_features": CLIN7, "clin7_training": bootstrap_ci(y_tr, p_tr_c7), "clin7_internal": bootstrap_ci(y_iv, p_iv_c7),
        "clin10_features": CLIN10, "clin10_training": bootstrap_ci(y_tr, p_tr_c10), "clin10_internal": bootstrap_ci(y_iv, p_iv_c10),
    },
    "delong_vs_lr5": delong_vs_lr5,
    "full_pipeline_optimism": full_pipeline_summary,
    "pmsampsize": pmsampsize,
    "lr5_equation": {
        "features": FEATS5, "scaler_mean": [float(x) for x in means], "scaler_sd": [float(x) for x in stds],
        "beta_std": [float(x) for x in w_std], "intercept_std": float(b_std),
        "alpha_raw": [float(x) for x in alpha_j], "intercept_raw": float(alpha_0),
        "local_update_params": local_update_params, "coef_table": coef_table,
    },
    "calibration_lr5": {
        "internal": cal_iv, "external_raw": cal_ev_raw, "external_cv_int": cal_ev_cv_int, "external_cv_log": cal_ev_cv_log
    },
    "thresholds_lr5": thresholds_lr5,
    "subgroups_lr5": subgroups,
    "shap_lr5": {"base_logit": float(b_std), "mean_abs_train": mean_abs_tr, "vignettes": vignettes},
    "lasso_stability": prior_res["lasso_stability"],
}

with open(f"{INT_DIR}/r2_v2_results.json", "w") as f:
    json.dump(out, f, indent=2)

np.savez(
    f"{INT_DIR}/r2_v2_predictions.npz",
    y_tr=y_tr, y_iv=y_iv, y_ev=y_ev,
    p_tr_lr5=p_tr_lr5, p_iv_lr5=p_iv_lr5, p_ev_lr5=p_ev_lr5,
    p_ev_cv_int=p_ev_cv_int, p_ev_cv_log=p_ev_cv_log,
    p_iv_lr4=p_iv_lr4, p_ev_lr4=p_ev_lr4,
    p_iv_c7=p_iv_c7, p_iv_c10=p_iv_c10,
)
print("\nSaved r2_v2_results.json & r2_v2_predictions.npz successfully!")
print("ESC-2021 Center 1 LVEF dist:", c1_lvef_dist)
print("ESC-2021 Internal LVEF subgroups:", subgroups["internal_lvef"])
