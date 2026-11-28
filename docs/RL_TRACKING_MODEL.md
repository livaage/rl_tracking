# Reinforcement Learning for Track Hit Selection

This document describes the RL-based track reconstruction model used in this project, including the Markov decision process (MDP), the pointer-network policy, and the DQN training setup. It is intended to support method sections in papers and technical reports.

---

## 1. Problem Formulation

We consider **track propagation** as a sequential decision problem: starting from a short **seed** (e.g. the first three hits of a truth track), the agent selects one hit per detector layer to extend the track. The detector is described by layers (barrel disks or cylinders); each layer contains many hits from multiple particles. The goal is to choose the hit that belongs to the same particle as the seed, despite confusion from nearby hits and multiple crossing tracks.

The process is **episodic**: one episode corresponds to propagating a single track from its seed until no further layers are available or a terminal condition is met. Each **step** is the choice of a hit on the next target layer; the chosen hit is then appended to the track and used to predict the next layer.

---

## 2. Markov Decision Process

### 2.1 State \( s_t \)

The state encodes the current track context and the next layer to be considered. It is a real-valued feature vector built from:

- **Last accepted hit**: normalised coordinates \( (z, x, y) \) (e.g. scaled by 300 cm).
- **Recent deltas**: \( (\Delta z, \Delta x, \Delta y) \) from the previous hit to the last (scaled by ~50 cm).
- **Predicted next point**: deltas from the last hit to the straight-line prediction on the target layer (same scale).
- **Target layer**: normalised layer identifier (e.g. scale ~50).
- **Progress**: remaining ratio of hits (remaining truth hits / total truth hits for the track).
- **Line geometry**: slope and intercept of the current straight-line fit in \( (x,z) \) and \( (y,z) \) (e.g. slope scale ~5, intercept scale ~300 cm).
- **Seed momentum proxy**: norm of the seed direction vector and its transverse component (e.g. scale ~100).

Optional **reduced** state sets drop the first three “delta” components. All features can be **normalised** by fixed scales so that inputs lie in a reasonable range. The state dimension is therefore \( d_s \) (e.g. 17 in “full” mode or 14 in “reduced”).

### 2.2 Action \( a_t \)

The action is a **discrete choice over candidate hits** on the current target layer. At each step, the environment:

1. Fits a straight line to the last few accepted hits (see Section 3).
2. Intersects that line with the target layer to get a **predicted point**.
3. Selects up to \( K \) hits (e.g. \( K = 20 \)) whose distance to the prediction is below a threshold, sorted by distance, and optionally merges with a small “core” set to improve recall.

The action space is \( \mathcal{A} = \{0, 1, \ldots, K-1\} \): index \( a_t \) refers to the \( a_t \)-th candidate in this fixed-size list. A **mask** indicates which indices correspond to real hits (padding positions are invalid). The agent’s output is interpreted as the index of the hit to assign to the track.

### 2.3 Reward \( r_t \)

Two reward schemes are supported:

**Binary (default):**
\[
r_t = \begin{cases}
1 & \text{if the selected hit belongs to the truth track}, \\
0 & \text{otherwise}.
\end{cases}
\]

**Distance-based (optional):** If the selected hit is not the truth hit, a shaped reward can be used:
\[
r_t = \max\left(0,\; 1 - \frac{d}{\tau}\right),
\]
where \( d \) is the distance (e.g. to the prediction or to the truth hit) and \( \tau \) is a scale (e.g. 5 cm). Truth hits still receive \( r_t = 1 \). This encourages the policy to prefer hits closer to the true trajectory.

An optional **perfect-track bonus** can be added when the agent completes the track with all correct hits; it is applied at the end of the episode.

### 2.4 Transition

Given \( s_t \) and \( a_t \), the environment:

1. Appends the chosen hit to the list of accepted hits.
2. Advances the target layer (next truth layer or next in a predefined plan).
3. Re-fits the straight line to the updated accepted hits, recomputes the predicted point on the new layer, and builds the new candidate list and mask.
4. Constructs \( s_{t+1} \) and the new candidate features and mask.

The episode ends when there are no more layers to process or a maximum length is reached. **Done** states are terminal; the value of the next state is taken as zero in the Bellman update.

---

## 3. Straight-Line Propagation and Candidate Generation

Track propagation is **geometry-driven**: the trajectory is approximated by a straight line in 3D, consistent with high-\( p_{\mathrm{T}} \) tracks in a solenoidal field over a limited region.

### 3.1 Line Fit

The line is fitted to the last few accepted hits (e.g. last 3) by **principal component analysis (PCA)**:

1. Centroid: \( \boldsymbol{\mu} = \frac{1}{n}\sum_{i=1}^{n} \boldsymbol{p}_i \).
2. Centered points: \( \widetilde{\boldsymbol{p}}_i = \boldsymbol{p}_i - \boldsymbol{\mu} \).
3. Covariance: \( \mathbf{C} = \frac{1}{n-1} \sum_{i} \widetilde{\boldsymbol{p}}_i \widetilde{\boldsymbol{p}}_i^\top \).
4. Principal direction: unit eigenvector \( \boldsymbol{u} \) corresponding to the largest eigenvalue of \( \mathbf{C} \).
5. Orientation: flip \( \boldsymbol{u} \) so that \( \boldsymbol{u} \cdot (\boldsymbol{p}_n - \boldsymbol{p}_1) \geq 0 \).

The line is \( \boldsymbol{\ell}(\lambda) = \boldsymbol{\mu} + \lambda \boldsymbol{u} \).

### 3.2 Layer Intersection

Each detector layer is approximated as either a **disk** (constant \( z \), \( r_{\min} \leq r \leq r_{\max} \)) or a **cylinder** (constant \( r \), \( z_{\min} \leq z \leq z_{\max} \)). The predicted point is the intersection of the line with that surface:

- **Disk:** solve \( \mu_z + \lambda u_z = z_{\mathrm{layer}} \) for \( \lambda \), then \( \boldsymbol{p} = \boldsymbol{\mu} + \lambda \boldsymbol{u} \); discard if \( r \notin [r_{\min}, r_{\max}] \).
- **Cylinder:** solve \( \|\boldsymbol{\mu}_{xy} + \lambda \boldsymbol{u}_{xy}\|^2 = R^2 \) for \( \lambda > 0 \), then clip \( p_z \) to \( [z_{\min}, z_{\max}] \).

If there is no valid intersection, a fallback point (e.g. \( \boldsymbol{\mu} + \boldsymbol{u} \)) is used.

### 3.3 Candidates

All hits on the target layer that are not already on the track are scored by **distance** to the predicted point (or by residual to the line). Hits with distance \( \leq D_{\max} \) (e.g. 100 cm, possibly scaled by \( |\eta| \)) are kept, sorted by distance, and the first \( K \) form the candidate list. A boolean mask marks valid slots; the rest are padding. Candidate features passed to the policy are typically \( (x, y, z, r) \) per hit (and optionally in relative form).

---

## 4. Policy: Pointer Network

The policy scores each candidate hit and the agent selects the hit with the highest score (among valid ones). This is implemented as a **pointer network**: a state encoder produces a “query” and a hit encoder produces “keys,” and scores are compatibility scores between query and keys.

### 4.1 State Encoder

The state vector \( \boldsymbol{s} \in \mathbb{R}^{d_s} \) is mapped to a query vector \( \boldsymbol{q} \in \mathbb{R}^{d_h} \) (\( d_h = 256 \) in the code):

\[
\boldsymbol{q} = \mathrm{MLP}_{\mathrm{state}}(\boldsymbol{s}),
\]
with two hidden layers and ReLU. So \( \boldsymbol{q} \) is the current “context” of the track.

### 4.2 Hit Encoder

Each candidate hit is represented by a feature vector \( \boldsymbol{h}_j \in \mathbb{R}^{d_h'} \) (e.g. \( d_h' = 4 \) for \( (x, y, z, r) \)). A shared MLP maps each \( \boldsymbol{h}_j \) to a key \( \boldsymbol{k}_j \in \mathbb{R}^{d_h} \):

\[
\boldsymbol{k}_j = \mathrm{MLP}_{\mathrm{hit}}(\boldsymbol{h}_j).
\]

### 4.3 Scores (Q-values)

The score of action \( a \) (selecting the \( a \)-th candidate) is the **scaled dot-product** between the query and the \( a \)-th key:

\[
Q(s, a) = \frac{\boldsymbol{q}^\top \boldsymbol{k}_a}{\sqrt{d_h}}.
\]

Invalid (masked) candidates are assigned a large negative value (e.g. \( -10^6 \)) so they are never chosen. Scores are clipped to a fixed range (e.g. \( [-10, 50] \)) for training stability. The policy is **greedy** on these Q-values over valid actions: \( a_t = \arg\max_{a \in \mathcal{A}_{\mathrm{valid}}(s_t)} Q(s_t, a) \).

**Alternative (simple) scorer:** Some configurations use an MLP that takes the concatenation \( [\boldsymbol{s}; \boldsymbol{h}_j] \) and outputs a scalar score, without an explicit attention-style query/key split.

---

## 5. DQN Training

The agent is trained with **Deep Q-Networks (DQN)**: the same pointer network is used to approximate \( Q(s, a) \), and a separate **target network** (periodically copied from the online network) is used to form the Bellman target.

### 5.1 Bellman Target

For a transition \( (s_t, a_t, r_t, s_{t+1}, \mathrm{done}_t) \):

\[
y_t = r_t + \gamma \cdot (1 - \mathrm{done}_t) \cdot \max_{a'} Q_{\mathrm{target}}(s_{t+1}, a').
\]

Here \( Q_{\mathrm{target}} \) is the target network; \( \max_{a'} \) is over the candidate indices (invalid ones are masked to \( -\infty \) before taking the max). With \( \gamma = 0.99 \), the value of a correct hit is propagated backward along the episode.

### 5.2 Loss

The loss is **Huber** (smooth L1) between the current Q-value of the taken action and the target:

\[
\mathcal{L} = \mathbb{E}_{(s,a,r,s',d)\sim \mathcal{D}} \left[ \mathcal{H}_{\delta}\bigl( Q(s,a),\, y \bigr) \right],
\]
where \( y = r + \gamma (1-d) \max_{a'} Q_{\mathrm{target}}(s', a') \) and \( \mathcal{H}_{\delta}(u, v) \) is the Huber loss with threshold \( \delta \) (e.g. \( \delta = 10 \)). This is more robust to outliers than plain MSE while staying smooth near zero.

### 5.3 Replay and Exploration

- **Replay buffer:** Transitions \( (s_t, a_t, r_t, s_{t+1}, \mathrm{done}_t) \) plus candidate features and masks for \( s_t \) and \( s_{t+1} \) are stored. Mini-batches are sampled uniformly for the Q-network update.
- **\( \varepsilon \)-greedy:** With probability \( \varepsilon \), the action is chosen uniformly among valid candidate indices; with probability \( 1 - \varepsilon \), \( a_t = \arg\max_a Q(s_t, a) \). \( \varepsilon \) is decayed from \( \varepsilon_{\mathrm{start}} \) to \( \varepsilon_{\mathrm{end}} \) over training (e.g. over a fixed number of steps).
- **Target update:** The target network weights are set equal to the current Q-network every \( N_{\mathrm{sync}} \) steps (e.g. 10).

---

## 6. Evaluation Metrics

- **Hit accuracy (per step):** Fraction of steps where the selected hit is the truth hit for that layer.
- **Track efficiency:** Fraction of tracks that meet a success criterion (e.g. at least 75% of post-seed truth hits correctly selected).
- **Per-track hit accuracy:** For each track, fraction of correct hits among all steps; then averaged or histogrammed over tracks.

These are computed on a held-out validation or test set with a fixed (e.g. greedy) policy and optional \( \varepsilon = 0 \) for deterministic evaluation.

---

## 7. Summary of Notation

| Symbol | Meaning |
|--------|--------|
| \( s_t \) | State (track-context feature vector) at step \( t \) |
| \( a_t \) | Action (candidate hit index) |
| \( r_t \) | Reward (1 if correct hit, 0 or distance-based otherwise) |
| \( K \) | Max number of candidates per layer (e.g. 20) |
| \( \gamma \) | Discount factor (e.g. 0.99) |
| \( Q(s,a) \) | Q-value: score for selecting candidate \( a \) in state \( s \) |
| \( \boldsymbol{q}, \boldsymbol{k}_a \) | Query (from state) and key (from hit \( a \)) |
| \( d_h \) | Hidden dimension (e.g. 256) |
| \( \mathcal{D} \) | Replay buffer |

---

## 8. References to Code

- **Environment (MDP):** `src/rl_tracking/environment/tracking_env.py` — `StraightLineTrackingEnv` / `TrackingEnv`: state construction, candidate generation, reward, transition.
- **Geometry:** Same file — `_fit_line`, `_intersect_layer`, `_intersect_disk`, `_intersect_cylinder`; layer geometry from `physics/layer_info.csv`.
- **Pointer network:** `src/rl_tracking/models/pointer_network.py` — `PointerNetwork` (query/key + scaled dot-product), `SimplePointerNetwork` (MLP on \( [s; h_j] \)).
- **DQN and training:** `src/rl_tracking/lightning_modules/dqn.py` — `DQNLightning`: replay buffer, \( \varepsilon \)-greedy agent, Bellman target, Huber loss, target sync.
- **Agent:** `src/rl_tracking/environment/agent.py` — `Agent.get_action` uses the pointer network and mask to choose the best valid candidate or a random valid one under \( \varepsilon \)-greedy.
