# Brief literature review: wildfire agent-based models and AI-driven agents

Written 2026-12-08 as background for the GYE wildfire adaptation ABM. It is a
brief scan, not a systematic review: about ten web searches. Most claims below
come from abstracts, project pages and search summaries rather than full texts.
Items marked *(preprint)* are not peer reviewed. Check details before citing.

## 1. State of wildfire ABMs

Wildfire ABMs fall into two families that rarely meet. One works at the scale
of a single fire and covers evacuation over hours. The other works at landscape
scale and covers land management and mitigation over decades.

### 1a. Evacuation (event time scale)

- **Coupled fire, people and traffic platforms.** The best-known example is
  **WUI-NITY** (Wahlqvist, Ronchi et al., *Safety Science* 2021). It couples a
  FARSITE fire layer, a pedestrian response model and a traffic layer. Its
  traffic layer is macroscopic (LWR flow), not agent-based. Ronchi et al. (2019)
  classify approaches as "simplified" or "refined", where refined means
  physics-based fire, agent-based people and microscopic traffic. A 2023
  *Natural Hazards* paper proposes a 24-test verification protocol for such
  coupled models.
  [Lund portal](https://portal.research.lu.se/en/publications/the-simulation-of-wildland-urban-interface-fire-evacuation-the-wu/),
  [AJEM 2022](https://knowledge.aidr.org.au/resources/ajem-october-2022-evacuation-modelling-for-bushfire-the-wui-nity-simulation-platform/),
  [verification protocol](https://link.springer.com/article/10.1007/s11069-023-05913-2)
- **Reconstructions of real fires.**
  - Siam, Wang, Lindell & Chen built a multimodal ABM of the 2018 Mati, Greece
    fire. [NSF PAR](https://par.nsf.gov/servlets/purl/10313601)
  - A DOT-funded study reconstructed the 2018 Camp Fire to test short-notice
    evacuation and equity. [ROSAP](https://rosap.ntl.bts.gov/view/dot/66944/dot_66944_DS1.pdf)
  - A 2026 modular framework coupling fire spread, multimodal transport and
    dynamic routing was validated against an evacuation drill in Portugal.
    [Safety Science](https://www.sciencedirect.com/science/article/pii/S0925753526000913)
- **Household decision models are the weak link.**
  - Lovreglio, Kuligowski, Gwynne & Strahan (2019) argue that no
    household-behaviour model had yet been built to embed in a simulator. They
    propose a framework for one. [NIST](https://www.nist.gov/node/1606406)
  - A later conceptual Wildfire Decision Model formalises stay-or-leave and
    timing from nine literature-derived assumptions.
    [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11188047)
  - The usual theoretical anchor is Lindell & Perry's Protective Action Decision
    Model (PADM).
- **Survey-grounded behaviour.**
  - Lee & Ma (PacTrans 2022) drive evacuee agents with a stated-preference
    survey. [UW](https://digital.lib.washington.edu/researchworks/bitstreams/7219bf1e-db42-4f41-ac38-61434efc2fed/download)
  - A Boise State project pairs Idaho and Oregon household surveys with ABM
    evacuation runs.
    [Boise State](https://www.boisestate.edu/research-resilience/highlighted-research/household-response-to-wildfire/)
  - Discrete-choice "portfolio" models estimate several evacuation decisions
    jointly from Southern California and Carr Fire survey data.
    [Transportation](https://link.springer.com/article/10.1007/s11116-022-10275-y)
- **Emotion and social influence.** One study embeds fuzzy cognitive maps in an
  ABM to model emotional and social contagion.
  [Springer](https://link.springer.com/chapter/10.1007/978-3-032-21596-3_11)

### 1b. Mitigation and land management (multi-year scale)

- **Envision (Oregon State and USFS).** Envision is an agent-based landscape
  model with a wildfire module: fire-occurrence statistics plus a spread model
  over 1.2 to 3.2 million ha in central Oregon.
  - Spies et al. (2014, *Ecology and Society*) frame fire-prone forests as
    coupled human-natural systems.
    [Treesearch](https://research.fs.usda.gov/treesearch/47564)
  - Spies et al. (2017) compare management policies across ownerships.
    [PDF](https://research.fs.usda.gov/download/treesearch/54928.pdf)
  - Other papers report that fuel treatments prioritised too narrowly change
    fire activity little, and that past burned area suppresses future area
    burned by about 18% per unit.
    [Treesearch 54925](https://research.fs.usda.gov/treesearch/54925),
    [57187](https://research.fs.usda.gov/treesearch/57187)
- **Homeowner mitigation.** Olsen et al. (2017) estimated an empirical model of
  WUI homeowners' risk perception and mitigation, then ran it in an ABM for 50
  years. Perceived risk tracked modelled hazard but predicted mitigation only
  weakly. [Treesearch](https://research.fs.usda.gov/treesearch/54164)
- **Feedbacks.**
  - A coupled fire-simulator and land-change ABM found that treatment costs
    create stabilising feedbacks that weaken agents' response to rising risk.
    [Fire 6(7):276](https://mdpi.com/2571-6255/6/7/276/htm)
  - A system-dynamics study (not agent-based) shows risk-perception feedback can
    produce cyclical fire regimes.
    [Sci. Rep. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8960864)

**Gap.** I found no ABM that couples years of mitigation, insurance and tenure
decisions with within-season evacuation in the same agents. Visitor and tourist
populations also seem to be largely absent, which matters for park gateway
communities. The GYE model sits in this gap.

## 2. How AI models are entering these simulations

### 2a. Machine learning as the behaviour model (fit, then simulate)

- **Classifiers on evacuation surveys.**
  - The Kincade Fire (2019) work compares seven ML classifiers with logistic
    regression for evacuate-or-stay, using interpretable-ML explanations.
    [Natural Hazards Center](https://hazards.colorado.edu/quick-response-report/modeling-evacuation-behavior-in-the-2019-kincade-fire-sonoma-county-california)
  - A 2026 *(preprint)* study clusters and predicts evacuation timing and mode
    from a large multi-state MTurk survey.
    [arXiv 2603.02223](https://arxiv.org/pdf/2603.02223)
- **The hand-off is usually missing.** These papers mostly stop at prediction.
  Few feed the fitted model back into an ABM as the agents' decision rule. The
  pattern of fitting MNL or GBT models to survey data, plugging them in and
  checking signs on held-out data is uncommon in wildfire work.

### 2b. Reinforcement learning

- RL in wildfire is mainly used for **managers and machines**, not residents:
  - SimFire/SimHarness for land-management strategies (NeurIPS 2023 workshop).
    [arXiv 2311.15925](https://arxiv.org/abs/2311.15925v1)
  - UAV and UGV suppression agents in a cellular-automaton fire model
    *(preprint)*. [arXiv 2407.02613](https://arxiv.org/pdf/2407.02613)
  - PPO-trained helitack tactics *(preprint)*.
    [arXiv 2601.14238](https://arxiv.org/pdf/2601.14238)
  - Multi-agent Q-learning for evacuation routing, with one agent per
    intersection.
    [ISPRS 2026](https://isprs-archives.copernicus.org/articles/XLIX-M-1-2026/41/2026/isprs-archives-XLIX-M-1-2026-41-2026.pdf)
- I found no ABM that uses RL to represent residents' adaptive behaviour toward
  wildfire. Reviews note that RL evacuation work stays inside simulation and is
  still "nascent".

### 2c. Large language models as agents (fast-growing, 2024–2026)

- **Wildfire-specific.**
  - **AgentEvac** is open source and couples SUMO traffic with LLM agents
    structured around PADM. They choose departure, route and destination. It
    supports replaying recorded LLM decisions and calibrating against
    after-action reports. [GitHub](https://github.com/legend5teve/AgentEvac)
  - **FLARE** *(preprint 2025)* uses LLMs plus behavioural theory to predict
    evacuation decisions from post-fire surveys. It reports about 20% gains over
    theory-informed behavioural models across three datasets. It predicts only
    binary evacuate-or-stay and does not run a simulation.
    [arXiv 2502.17701](https://arxiv.org/abs/2502.17701)
  - **EGU26-3725** (Yang, Zhang & Gu) uses LLMs as the decision component for
    pedestrian and vehicle agents, with batch prompting for scale.
    [EGU abstract](https://meetingorganizer.copernicus.org/EGU26/EGU26-3725.html)
  - **LLM-guided evacuation coordination** *(preprint, AAMAS 2026 demo)* uses an
    LLM "commander" that routes evacuees, with episodic memory. It reports 74%
    zero-shot and 83% with memory.
    [arXiv 2612.06777](https://arxiv.org/abs/2612.06777)
- **Adjacent hazards.**
  - LLM agents in a building-fire cellular automaton.
    [Safety Science 2025](https://www.sciencedirect.com/science/article/abs/pii/S0925753525001602)
  - Survey-aligned LLM agents for disaster risk perception, over 5,864
    scenarios. [Systems 13(4):240](https://doi.org/10.3390/systems13040240)
  - Persona-driven emergency agents *(preprint)*, where the persona traits
    largely set the outcome. [arXiv 2606.31038](https://arxiv.org/pdf/2606.31038)
  - LLMs as respondents to disaster-preparedness surveys *(preprint)*. They
    match many marginals but drift toward socially desirable answers on
    sensitive items. [arXiv 2605.19229](https://arxiv.org/pdf/2605.19229)
- **Methodological backdrop.**
  - Argyle et al. (2023, *Political Analysis*) introduce "silicon samples" and
    "algorithmic fidelity". [arXiv 2209.06899](https://arxiv.org/abs/2209.06899)
  - Larooij & Törnberg (2025, *AI Review*) argue that **validation is the
    central unsolved problem** of generative ABMs. Most studies rely on face
    validity or believability. They also argue that LLM opacity, bias and
    stochasticity can make validation harder than with classical ABMs.
    [Springer](https://link.springer.com/article/10.1007/s10462-025-11412-6)
  - Further overviews: Adornetto et al. (IEEE TAI 2025)
    ([MIT Media Lab](https://www.media.mit.edu/publications/generative-agents-in-agent-based-modeling-overview-validation-and-emerging-challenges/));
    Taillandier et al. (2025, arguing for hybrid LLM plus GAMA or NetLogo
    designs) ([arXiv 2507.19364](https://arxiv.org/pdf/2507.19364v2)); and Gao
    et al. (2023 survey) ([arXiv 2312.11970](https://export.arxiv.org/pdf/2312.11970)).

## 3. Takeaways for this project

1. **Validation design is the differentiator.**
   - The field's main criticism of LLM ABMs is believability-only validation.
   - The spec's known-truth set-up answers that directly: a synthetic
     random-utility truth, planted-error checks, sign recovery on held-out data,
     and comparison of stylized facts.
   - I saw no wildfire LLM-ABM paper that tests against a known ground truth.
2. **Swappable backends are uncommon.** Most papers commit to a single decision
   engine. Running the same world with rules, random, MNL/GBT, LLM and RL
   backends under a common-random-numbers design allows direct like-for-like
   comparison that is largely missing from the literature.
3. **Robustness and reproducibility are thin elsewhere.**
   - AgentEvac's decision replay is the nearest analogue to the response cache.
   - Prompt paraphrase, option shuffling and persona-off ablations are rarely
     reported. They speak to the stochasticity and bias concerns raised by
     Larooij & Törnberg and by the survey-LLM studies.
4. **Scope gaps worth stating in a paper.**
   - (a) Coupling decades of mitigation and insurance with within-season
     evacuation.
   - (b) Tourists and visitors as a separate agent class.
   - (c) RL for residents rather than responders.
   - (d) Wildfire LLM work so far mostly predicts binary choices. Timing and
     route choice are still open; the delay model here covers timing.
5. **Known LLM failure modes to test for.**
   - Persona traits dominating outcomes.
   - Drift toward socially desirable answers.
   - Bias toward the cultures most represented in training data.
   - The stylized-fact suite can catch these if it includes flipped-truth
     controls.

## Search notes

The searches covered:
- wildfire ABM evacuation reviews;
- coupled human-natural mitigation ABMs;
- WUI-NITY and Envision;
- ML and discrete choice on evacuation surveys;
- RL for wildfire;
- LLM evacuation agents;
- generative-ABM validation reviews;
- silicon sampling.

Not covered:
- grey literature from agencies (CAL FIRE, NWCG);
- non-English work;
- Australian bushfire ABMs beyond a single hit (arXiv 1909.00991);
- insurance-market ABMs.

## 4. Main issues for RL as a resident-behaviour backend

This section is my own analysis, not drawn from sources. Its starting point is
the finding in section 2b that published wildfire RL controls responders and
routing, never residents. The spec already frames RL as a normative benchmark,
not a model of realism. Even so, these issues decide whether that benchmark
means anything.

1. **The reward decides everything, and its weights are placeholders.**
   - The reward is minus (structure loss + harm proxy + mitigation cost +
     evacuation cost).
   - The relative weights fix the optimum. For example, if the expected harm
     from staying is below the cost of evacuating, the optimal policy never
     leaves.
   - "Beats the rule baseline on reward" is a low bar, and it holds only for
     the chosen weights.
   - Sweep the weights and report how much the policy changes. Watch for reward
     hacking, such as mitigation timed to exploit how structure loss is
     computed.
2. **Optimal is not observed, so the gap is the result.**
   - RL will deliberately violate stylized facts that are not optimal. One
     example is tourists responding late: an RL tourist with the same
     observations will not be slow unless its observations are restricted.
   - Score RL on the stylized-fact suite anyway, but read a failure as "people
     depart from the optimum here", not as a bug.
3. **What the agent sees is a modelling choice.**
   - With the true fire state it has perfect foresight, which no resident has.
   - The observations need to match the cues the other backends get: warnings,
     smoke and flames, neighbours, memory.
   - The problem is partially observable, so the policy may need memory (a
     recurrent network or stacked cues).
4. **Rare, delayed, noisy rewards.**
   - Any one household sees few fires.
   - Mitigation pays off years later, and only if a fire arrives.
   - Credit assignment across a 30-year horizon gives high-variance gradients,
     and the discount factor becomes a behavioural assumption.
5. **Two time scales in one environment.** Yearly choices (mitigation,
   insurance, tenure) and within-event steps (minutes) differ by orders of
   magnitude. Separate policies, or step lengths that vary by kind, will train
   better than a single flat MDP.
6. **Exploiting the simulator.**
   - The fire spread and warning distances are stylized and deterministic in
     structure. PPO will learn those artifacts, for example leaving exactly one
     tick before the "go" distance.
   - Randomizing the fire, warning and traffic parameters during training
     limits this.
   - Normative conclusions are only as good as the world model.
7. **Multi-agent effects.**
   - Congestion and social influence make each agent's best response depend on
     the others, so the environment is non-stationary.
   - Equilibria may be multiple and depend on the seed. That is why the spec
     requires training-seed variance.
   - Parameter sharing per agent type can collapse within-type heterogeneity
     unless agent attributes are in the observation.
8. **Policy experiments: retrain or not.**
   - A frozen policy shows how today's optimal behaviour fares under a new
     policy.
   - A retrained policy shows how the optimum shifts. This is the Lucas
     critique, and it overstates how fast people adapt.
   - The two answer different questions, and retraining multiplies compute.
9. **Practical problems.**
   - Masking: renters cannot do structural mitigation. This needs MaskablePPO
     (sb3-contrib) or RLlib masking; plain SB3 PPO has none.
   - Compute: a Mesa world steps slowly next to the millions of steps PPO
     needs, so vectorize or shrink the world.
   - Reproducibility: keep a fixed number of random draws per decision to
     preserve common random numbers, sample from the policy rather than take
     the argmax, and version checkpoints like the behavioural models.

**Bridges toward descriptive RL:**
- Entropy-regularized or quantal-response policies, a soft form of bounded
  rationality.
- Behaviour cloning from the MNL, then RL fine-tuning with a KL penalty toward
  that prior.
- Inverse RL that estimates the reward from survey or observed data. The spec
  lists this as a later option.
