### Technical Reference: Latent-Euclidean Joint-Embedding Predictive Architecture (LeJEPA)from the paper LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristic https://arxiv.org/abs/2511.08544

#### Summary
LeJEPA is a Joint-Embedding Predictive Architecture (JEPA) designed for self-supervised learning, leveraging a novel technique: **Sketched Isotropic Gaussian Regularization (SIGReg)**. The objective compels embedding distributions to conform to an **isotropic Gaussian** distribution, proven mathematically optimal for minimizing generalized downstream task risk. LeJEPA operates without heuristics such as stop-gradients, teacher-student networks, or explicit hyper-parameter schedulers. The complexity is linear in sample size, $O(N)$, enabling highly scalable implementation.

***

#### Mathematical Formulations and Equations (LaTeX Format)

*   **Optimal Embedding Distribution:** The unique optimal distribution for minimizing integrated square bias (ISB) for non-linear probes (k-NN, Kernel) is the **isotropic Gaussian**.

*   **Ridge Regression (OLS) Estimator (Used for Evaluation Context):**
    $$\hat{\boldsymbol{\beta}} = \arg \min_{\boldsymbol{\beta} \in \mathbb{R}^{K}} \|\mathbf{y} - \mathbf{Z}\boldsymbol{\beta}\|_{2}^{2} + \lambda\|\boldsymbol{\beta}\|_{2}^{2} \quad \text{(OLS)}$$

*   **Sketched Isotropic Gaussian Regularization (SIGReg):**
    $$\text{SIGReg}_{T}(\mathbf{A}, \{\mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}_{n})\}_{n=1}^{N}) \triangleq \frac{1}{|\mathbf{A}|} \sum_{\mathbf{a} \in \mathbf{A}} T(\{\mathbf{a}^{\top} \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}_{n})\}_{n=1}^{N}) \quad \text{(SIGReg)}$$
    Where $\mathbf{A} \triangleq \{\mathbf{a}_{1}, \ldots, \mathbf{a}_{M}\}$ is the set of sampled directions, and $T$ is the Epps-Pulley statistic.

*   **Epps–Pulley Statistic (Univariate Test $T$):**
    $$EP = N \int_{-\infty}^{\infty} \left| \hat{\varphi}_{X}(t) - \phi(t) \right|^{2} w(t)dt \quad \text{(Epps–Pulley)}$$
    Where $N$ is the number of samples, $\hat{\varphi}_{X}(t)$ is the Empirical Characteristic Function (ECF), $\phi(t)$ is the theoretical characteristic function (CF) of $\mathcal{N}(0, 1)$, and $w(t)$ is a weight function.

*   **Empirical Characteristic Function (ECF):**
    $$\hat{\varphi}_{X}(t) = \frac{1}{N} \sum_{j=1}^{N} e^{itX_{j}}$$

*   **Prediction Loss Component ($\mathcal{L}_{\text{pred}}$):**
    $$\mathcal{L}_{\text{pred}}(\{\mathbf{z}_{n,v}\}_{v=1}^{V}) = \frac{1}{V} \sum_{v'=1}^{V} \|\boldsymbol{\mu}_{n} - \mathbf{z}_{n,v'}\|_{2}^{2}$$
    Where $\mathbf{z}_{n,v'}$ are embeddings of all views (global $V_g$ and local $V_l$) and $\boldsymbol{\mu}_{n}$ is the mean of the global views:
    $$\boldsymbol{\mu}_{n} \triangleq \frac{1}{V_{g}} \sum_{v=1}^{V_{g}} \mathbf{z}_{n,v}$$

*   **Total LeJEPA Loss:**
    $$\mathcal{L}_{\text{LeJEPA}}(\{\mathbf{x}_{n,v}\}_{n,v=1}^{B,V}) = \lambda \frac{1}{V} \sum_{v=1}^{V} \text{SIGReg}(\{\mathbf{z}_{n,v}\}_{n=1}^{B}) + \frac{1}{B} \sum_{n=1}^{B} \mathcal{L}_{\text{pred}}(\{\mathbf{z}_{n,v}\}_{v=1}^{V}) \quad \text{(LeJEPA)}$$
    Where $B$ is the minibatch size and $\lambda$ is the trade-off hyperparameter.

***

#### Algorithms

*   **Algorithm 1: SIGReg (Epps-Pulley Statistic)**
    ```python
    def SIGReg(x, global_step, num_slices=256):
        # x: (N, K) tensor of embeddings, N=minibatch size, K=embedding dim.
        # global_step: used for generator seed synchronization (DDP support)
        
        # 1. Slice sampling (A: (K, num_slices) matrix)
        g = torch.Generator(device=x.device)
        g.manual_seed(global_step)
        proj_shape = (x.size(1), num_slices)
        A = torch.randn(proj_shape, generator=g, device=x.device)
        A /= A.norm(p=2, dim=0)
        
        # 2. Integration points (t: 1D tensor)
        t = torch.linspace(-5, 5, 17, device=x.device) 
        
        # 3. Theoretical CF for N(0, 1) and Gaussian window weight (exp_f)
        exp_f = torch.exp(-0.5 * t**2) 
        
        # 4. Empirical CF Calculation 
        # Projection of embeddings onto slices (x_t: N x M matrix of projections)
        x_proj = x @ A 
        x_t_projection_time = x_proj.unsqueeze(2) * t.unsqueeze(0).unsqueeze(0) # (N, M, T)
        
        # ECF: Average of complex exponentials over N samples
        ecf = (1j * x_t_projection_time).exp().mean(0) # (M, T)
        
        # Distributed synchronization (if required, pseudo-code assumes 'all_reduce' function exists)
        # ecf = all_reduce(ecf, op="AVG") 
        
        # 5. Weighted L2 distance (trapezoidal integration)
        err = (ecf - exp_f).abs().square().mul(exp_f)
        # N_total = x.size(0) * world_size 
        T = torch.trapz(err, t, dim=1) # * N_total (scaling factor depends on desired scaling)
        
        # Return mean SIGReg loss over all slices
        return T.mean() 
    ```

*   **Algorithm 2: LeJEPA Loss Function**
    ```python
    def LeJEPA(global_views, all_views, lambd, bs, K):
        # global_views: list of V_g tensors (global views)
        # all_views: list of V tensors (all views, V_g + V_l)
        # lambd: scalar trade-off parameter
        # bs: batch size, K: embedding dimension
        
        # 1. Embedding of views (assuming 'forward' is the encoder f_theta)
        g_emb = forward(torch.cat(global_views)) # (V_g * bs, K)
        a_emb = forward(torch.cat(all_views))    # (V * bs, K)
        
        # 2. Calculate Prediction Loss (L_pred)
        centers = g_emb.view(-1, bs, K).mean(0) # mu_n: (bs, K) - mean over V_g
        a_emb_reshaped = a_emb.view(-1, bs, K)   # (V, bs, K)
        
        # L_pred: mean over all views of || mu_n - z_v'||^2
        # sim = (centers.unsqueeze(0) - a_emb_reshaped).square().mean() 
        
        # Re-ordering terms for explicit prediction objective:
        diff = a_emb_reshaped - centers.unsqueeze(0)
        sim = diff.square().sum(dim=2).mean() # Mean over V, B, K (equivalent to L_pred)

        
        # 3. Calculate SIGReg Loss
        # Ensure input to SIGReg is (N, K) format (bs, K)
        # sig_reg_list is computed for each view v in V
        sig_reg_tensors = []
        for emb in a_emb_reshaped: 
            sig_reg_tensors.append(SIGReg(emb, global_step, num_slices=1024))
        
        sig_reg = torch.mean(torch.stack(sig_reg_tensors)) # Mean over all V views
        
        # 4. Total LeJEPA Loss
        return (1.0 - lambd) * sim + lambd * sig_reg 
    ```

***

#### Model Architectures

*   **Encoder ($f_{\boldsymbol{\theta}}$):** Maps $\mathbb{R}^{D} \to \mathbb{R}^{K}$. Supports **ViTs, ConvNeXts, ResNets, MaxViTs, and Swin Transformers**.
*   **Maximum Scale Tested:** ViT-gigantic (1.8B parameters).

| Architecture | Parameters | ImageNet-1k Linear Probe Top-1 Acc. |
| :--- | :--- | :--- |
| ViT-H/14 | N/A | 79.0% |
| ViT-Large | 0.3B | 77.1% (Online Linear Probe) |
| ConvNextV2-Huge | 0.6B | 78.5% (Online Linear Probe) |

*   **Key Design Choices:**
    *   **Projector Layers:** Up to 3 layers tested.
    *   **Embedding/Projector Dimensions ($K$):** Tested $K \in \{512, 2048\}$.
    *   **Predictor/Teacher Network:** Optional; inclusion provides small gains (consistent with SWA) but is **not necessary** to prevent collapse.
    *   **Register Tokens:** Not required for stability.

***

#### Hyperparameters and Training Procedures

| Parameter | Recommended/Default Value | Tested Range/Options | Source |
| :--- | :--- | :--- | :--- |
| **Trade-off $\lambda$** | $0.05$ | $\{0.001, \dots, 0.500\}$ | |
| **Total Views $V$** | $8$ (e.g., $V_g=2, V_l=6$) | $4, 6, 8, 10$ | |
| **Global Views $V_g$** | $2$ | $1, 2, 4$ | |
| **Global View Resolution** | $224 \times 224$ | N/A | |
| **Local View Resolution** | $96 \times 96$ | N/A | |
| **Batch Size $B$ (Minibatch)**| $\ge 128$ | $\{128, 256, 512, 1024\}$ | |
| **Optimizer** | AdamW | N/A | |
| **Learning Rate (lr)** | N/A | $\{5e-3, 5e-4\}$ | |
| **Weight Decay (wd)** | N/A | $\{1e-1, 1e-2, 1e-5\}$ | |
| **lr Schedule** | Linear warm-up cosine-annealing | N/A | |
| **Pretraining Epochs (IN-1K)**| 100 | N/A | |

***

#### Loss Functions and Optimization Details

*   **Core Objective:** Minimization of $\mathcal{L}_{\text{LeJEPA}}$, combining prediction loss and SIGReg.
*   **SIGReg Complexity:** $O(N)$ time and memory complexity, where $N$ is the minibatch size.
*   **Epps-Pulley Integration Parameters (Recommended):**
    *   Number of slices $|\mathbf{A}|$: $1024$.
    *   Integration points (knots): $17$.
    *   Integration domain: $[-5, 5]$.
    *   Quadrature: Trapezoidal rule approximation.
*   **SIGReg Gradient Stability:** The Epps-Pulley test provides uniformly bounded gradients and curvature, preventing unstable training regardless of the input distribution.

***

#### Dataset Specifications and Preprocessing Steps

| Dataset | Training Samples | Task/Use Case |
| :--- | :--- | :--- |
| ImageNet-1k (IN-1K) | $\approx 1.3$ M | Foundation Model Pretraining, Benchmark |
| ImageNet-100 (IN-100) | N/A | Ablation Study |
| Galaxy10 | $11,008$ | In-Domain Pretraining (Non-natural Images) |
| Food101 | $75,750$ | In-Domain Pretraining |
| Flowers102 | $1,020$ | In-Domain Pretraining (Tiny Dataset) |

*   **View Generation:** $V_g=2$ global views ($224 \times 224$) and $V_l$ local views ($96 \times 96$) are used. Views are defined as transformations or corruptions (e.g., masking, cropping, blurring, geometric/photometric transforms).

***

#### Evaluation Metrics and Benchmarks

*   **Linear Probing (Frozen Backbone):** Top-1 Classification Accuracy (\%) on ImageNet-1K/transfer datasets.
*   **Full Finetuning:** Top-1 Classification Accuracy (\%).
*   **Few-shot Learning:** Top-1 Classification Accuracy (\%) for $1$-shot and $10$-shot regimes.
*   **Training Loss Correlation:** Spearman correlation ($\rho_s$) between the scaled training loss $\left(\mathcal{L}_{\text{LeJEPA}} / \lambda^{\alpha}\right)$ and downstream test accuracy.
    *   Optimal scaling factor: $\alpha \approx 0.4$.
    *   Achieved correlation ($\rho_s$): Up to $99\%$.
*   **Theoretical Benchmarks:** Integrated Squared Bias (ISB) used to theoretically prove isotropic Gaussian optimality for general probing tasks.

***

#### Implementation-Critical Design Choices

| Feature | Technical Specification | Rationale/Benefit |
| :--- | :--- | :--- |
| **Embedding Target Distribution** | Isotropic Gaussian ($\mathcal{N}(0, I)$) | Unique minimum for worst-case downstream risk. |
| **Anti-Collapse Mechanism** | SIGReg (Sketched Isotropic Gaussian Regularization) | Eliminates collapse by construction; removes need for heuristics (e.g., stop-gradient). |
| **Sampling Directions ($\mathbf{A}$)** | Random unit-norm projections $\mathbf{a} \in \mathcal{S}^{K-1}$. | Bypasses the curse of dimensionality by leveraging smoothness. |
| **Direction Resampling** | Resampling $M=|\mathbf{A}|$ directions at *every* gradient step. | Provides significant coverage boost, superior to fixed direction sets. |
| **Statistic Selection** | Epps-Pulley test on 1D projections. | Ensures stable, bounded gradients and differentiability via Characteristic Functions (CF). |
| **Prediction Target** | Mean of global view embeddings ($\boldsymbol{\mu}_{n}$). | Provides prediction target without requiring a separate predictor network (unlike asymmetric JEPAs). |
| **Distributed Training** | Achieved by averaging ECF (complex exponentials) using efficient `all_reduce` operations. | Enables distributed training with linear complexity. |

***

*Clarification:* The complexity bound for the ECF gradient is $\left|\frac{\partial D_{V}}{\partial X_{i}}\right| \leq \frac{4}{N s^{2}}$, where $s$ is the bandwidth parameter of the Gaussian weight function $w(t)=e^{-s^2 t^2}$ (if $\sigma$ in $w(t)=e^{-t^2/\sigma^2}$ is defined as $1/s^2$). Since the implementation uses $\sigma=1$ (implied by comparing $w(t)=e^{-t^2/\sigma^2}$ with the definition of $\exp\_f$ using $-0.5*t^2$ in Algorithm 1, where the theoretical CF and weight are combined), the gradient bound is tightly controlled by $N$.