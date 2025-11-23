### **Project Name:** Ghost-JEPA (Minecraft Agent)

### **Core Philosophy**
Instead of predicting the next *frame* (pixels), the agent predicts the next *latent state* $z_{t+1}$ given the current state $z_t$ and action $a_t$. Crucially, you will enforce that the latent space follows an **Isotropic Gaussian** distribution using **SIGReg**, as defined in the LeJEPA paper. This ensures the latent space is "flat" and navigable, making it ideal for a lightweight planner.

---

### **Phase 1: The World Model (LeJEPA Training)**

This phase trains the "physics engine" of the agent. It learns that *punching a tree* results in *wood in inventory*, purely by observing embedding transitions.

#### **1. Data Pipeline**
* **Source:** **MineRL** (v0 or BASALT). Use the `MineRLTreechop-v0` or `ObtainDiamond` subset to start small.
* **Preprocessing (Critical):**
    * **Observations:** Resize frames to $224 \times 224$ (standard ViT input).
    * **Action Space Discretization:** Raw MineRL actions are complex (continuous camera + discrete buttons). You must discretize them to make the predictor $g_\phi(z_t, a_t)$ manageable.
        * *Recommendation:* Use the **STEVE-1** or **VPT** action quantization scheme. Discretize camera movement into bins (e.g., 11x11 grid) and flatten inventory actions. This turns actions into tokens.

#### **2. Architecture (The LeJEPA Config)**
Adhering to [2511.08544], avoid heavy asymmetrical architectures.
* **Encoder ($f_\theta$):** **ViT-Small** or **ViT-Base** (patch size 16).
    * *Why?* LeJEPA shows stability across architectures. A smaller ViT allows faster iteration for a solo dev.
    * *Output:* A vector $z_t \in \mathbb{R}^K$ (e.g., $K=256$ or $512$).
* **Predictor ($g_\phi$):** A simple Multi-Layer Perceptron (MLP) or a shallow Transformer (2-3 layers).
    * *Input:* Concatenation of $z_t$ and Action Embedding $Emb(a_t)$.
    * *Output:* Predicted $\hat{z}_{t+1}$.

#### **3. The Loss Function (The "Secret Sauce")**
This is where you strictly follow LeJEPA to avoid collapse without stop-gradients.
$$\mathcal{L} = (1-\lambda)\mathcal{L}_{pred} + \lambda\mathcal{L}_{SIGReg}$$

* **Prediction Loss ($\mathcal{L}_{pred}$):** Simple L2 distance between predicted next state and actual encoded next state.
    $$\mathcal{L}_{pred} = || g_\phi(f_\theta(x_t), a_t) - f_\theta(x_{t+1}) ||^2_2$$
* **SIGReg Loss ($\mathcal{L}_{SIGReg}$):** This forces the embeddings $z$ to look like a ball (Isotropic Gaussian).
    * **Step 1 (Random Projections):** Generate a random matrix $A \in \mathbb{R}^{K \times M}$ (e.g., $M=128$ slices). Normalize columns to unit length.
    * **Step 2 (Project):** Project your batch of embeddings $Z$ onto these lines: $Z_{proj} = Z \cdot A$.
    * **Step 3 (Epps-Pulley Test):** Calculate the Epps-Pulley statistic on these 1D projections to measure how "Gaussian" they are.
    * *Code Hint:* The paper claims this can be implemented in ~50 lines of PyTorch. It uses an analytical formula involving sums of exponentials (Characteristic Functions).

**Implementation Detail:** Do *not* use a Target Network (EMA) or Stop-Gradient. Train $f_\theta$ and $g_\phi$ end-to-end.

---

### **Phase 2: The "Ghost" Planner (Policy)**

Now that you have a trained World Model ($f_\theta, g_\phi$) and a "navigable" latent space (thanks to SIGReg), you build the agent.

#### **Strategy: Latent Forward Consistency**
Instead of a massive policy network, you use the World Model to "dream" one step ahead.

1.  **Goal Definition:**
    * *Option A (Imitation):* At timestep $t$, look at the replay to see what the pro gamer's state was at $t+10$. Encode that future frame as $z_{goal}$.
    * *Option B (Goal Image):* Provide a static image of "Diamonds in inventory" and encode it as $z_{goal}$.

2.  **The Planner (Inverse Dynamics):**
    * Since the latent space is Isotropic (Euclidean distance = Semantic distance), "winning" means getting closer to $z_{goal}$.
    * **Search:** Sample $N$ random actions $\{a_1, ..., a_N\}$.
    * **Predict:** $\hat{z}_{i} = g_\phi(z_{current}, a_i)$.
    * **Select:** Choose action $a_i$ that minimizes $||\hat{z}_{i} - z_{goal}||_2$.

*Note:* For a solo dev, **Option A (Behavioral Cloning via Latent Planning)** is easiest. You train a small "Goal Predictor" that just outputs "Where should I be in 5 seconds?" as a vector $z_{goal}$. The planner then finds the action to get there using the LeJEPA world model.

---

### **Technical Roadmap for Solo Dev**

#### **Step 1: The LeJEPA Proof-of-Concept (1 Week)**
* **Goal:** Validate SIGReg prevents collapse on a toy problem (e.g., MNIST or CIFAR-10).
* **Action:** Implement the `SIGReg` loss function in PyTorch.
    * Implement the **Epps-Pulley statistic** (Eq. in Section 4.2 of the paper).
    * Verify that embeddings form a Gaussian ball and don't collapse to a single point.

#### **Step 2: Data Pipeline (1 Week)**
* Download MineRL `Treechop` dataset.
* Write a script to discretize actions (use `steve1_utils` or similar from GitHub).
* Create a Dataloader that yields tuples: `(current_frame, action, next_frame)`.

#### **Step 3: Train World Model (2-3 Weeks)**
* Backbone: ViT-Small (pretrained on ImageNet or trained from scratch).
* Training: Run LeJEPA training. Monitor the **Correlation** between your Training Loss and a linear probe accuracy (e.g., can it predict "Is tree in front of me?"). LeJEPA paper claims high correlation, allowing you to trust the loss metric.

#### **Step 4: The "Ghost" Inference**
* Load a replay.
* At every frame, hide the expert's action.
* Use your World Model + Planner to predict the action.
* Compare your chosen action to the expert's action (Top-1 / Top-5 Accuracy).

### **Phase 3: The Planner (MacBook M4)

* Goal: Run the agent. Once the World Model is trained, download the .pth file to your Mac.
* Inference is cheap. Your M4 can easily run the trained ViT model and the search planner in real-time to control the game.
* This is the "cool factor"—running the AI locally on your laptop to play the game.

### **Why this is Feasible for a Solo Dev:**
1.  **Linear Scaling:** SIGReg scales linearly $O(N)$. You don't need massive batches (LeJEPA works with batch size 128, unlike SimCLR/CLIP which need 4096+).
2.  **No Pixel Decoder:** You never train a decoder to recreate the Minecraft screen (saves ~50% compute).
3.  **Single Hyperparameter:** LeJEPA primarily tunes $\lambda$ (balance between prediction and regularization). You won't spend months tuning temperature schedules or momentum parameters.

### **Relevant Paper Specifications (for code)**
* **SIGReg Slices ($M$):** 128 or 256 random projections is sufficient.
* **Projection:** Resample the projection matrix $A$ every iteration (stochastic approximation).
* **Loss Weight ($\lambda$):** Paper suggests starting around 0.5, but this depends on your specific scale.

This project is technically rigorous, novel (applying LeJEPA to RL/Minecraft), and feasible. It moves beyond "black box" agents to one that demonstrates an actual understanding of cause-and-effect.