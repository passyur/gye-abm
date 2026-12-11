# Brief literature review: wildfire agent-based models and AI-driven agents

Written 2026-12-08 as background for the GYE wildfire adaptation ABM. It is a
brief scan, not a systematic review: about ten web searches. Most claims below
come from abstracts, project pages and search summaries rather than full texts.
Items marked *(preprint)* are not peer reviewed. Check details before citing.

**Citation check, 2026-12-10** (section 5 and FLARE only). Corrected: the authors of the ML-in-ABM
review (5d), what arXiv 2611.22926 compares (5c), the year of Heppenstall et al., what the
transport benchmark concludes, and that the departure-time study is about hurricanes. Still
unconfirmed: the GPT-4 and timing claims for Nishida et al., and whether every ML model beat the
logit in Xu & Lovreglio. Journal pages mostly refused to load, so these checks used abstracts,
repositories and one full text (FLARE). Sections 1 and 2 have not been checked.

## Summary

- **Two worlds of wildfire ABMs.**
  - *Evacuation models* cover hours (WUI-NITY, Camp and Mati fire
    reconstructions).
  - *Landscape and mitigation models* cover decades (Envision, homeowner
    ABMs).
  - Nobody couples the two, and visitors and tourists are largely missing.
- **Household decision rules are the weak link.**
  - Traditional ABMs use PADM-style thresholds, departure-time curves or
    survey-fitted logits.
  - Learning, where present, is simple: Bush–Mosteller or Roth–Erev rules, or
    imitation.
- **ML vs logit.**
  - ML usually predicts survey choices a little better (Kincade: CART beat LR),
    but the edge is narrow.
  - The dataset matters as well as the model, and a good logit often catches
    up.
  - Comparisons are almost all offline. The few done inside a running ABM show
    the choice of decision model changes outcomes a lot.
- **RL in wildfire is for responders, not residents.**
  - It is used for suppression, drones, land managers and routing.
  - No paper uses conventional RL to model residents.
  - The main issues for M7 are reward weights, what agents can observe, rare
    delayed rewards, two time scales, simulator exploits, multi-agent
    non-stationarity, and whether to retrain under policies.
- **LLM agents are growing fast but are poorly validated.**
  - Examples are AgentEvac, EGU26 and an LLM evacuation commander.
  - Reviews agree that validation, beyond "looks believable", is the unsolved
    problem.
  - Known failure modes: the persona dominates, socially desirable drift, and
    cultural bias.
- **FLARE (LLM prediction of wildfire evacuation, 2025 preprint).**
  - It predicts evacuate or stay from surveys, with 0.895 accuracy against 0.697
    (LR), 0.735 (RF) and 0.732 (hybrid choice).
  - Its decision model is PADM reduced to threat then risk, as structured
    prompts plus LLM-written perception scores grounded in survey data. There
    is no utility function.
  - Its "RL" is Reflexion-style memory of past wrong predictions, retrieved as
    examples. There is no policy network or numeric reward, and the LLM weights
    appear frozen (the paper does not say so outright).
  - It is a better *calibrator*, not an agent model: no simulation, timing,
    routes or interaction.
- **Where this project fits.**
  - It runs rules, behavioral (MNL/GBT), LLM and RL agents in the same world
    under common random numbers.
  - It validates them against a known synthetic truth.
  - I found nothing in the literature that does either.
  - A cheap gap to fill: a Roth–Erev or Bush–Mosteller learning-rules backend,
    giving descriptive learning across years.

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
    - *Its "RL" (checked in the v2 full text, §3.3 "Memory-based RL"):* a
      Reflexion-style verbal method, not RL in the usual sense. There is no
      policy network, PPO, Q-learning or bandit, and no numeric reward.
      - During a memory-building stage, each wrong prediction is logged along
        with the CoT, the context, a self-reflection and the true decision. The
        respondent's reported decision serves as the "reward".
      - At inference, reflection is switched off. The top-k most similar logged
        errors (cosine similarity) are retrieved into the prompt.
      - The LLM weights appear frozen.
    - *Details:* backbones GPT-4o, o3-mini and Claude-3.5. The surveys are Carr
      2018, Kincade 2019 and Marshall 2021. The baselines are LR, RF, a hybrid
      choice model and plain GPT-4o.
    - *Decision model (§3.1–3.2):* PADM, cut down to two stages, threat
      assessment then risk perception. Warning and information-source stages
      are not modelled separately.
      1. *Variable selection.* Survey items are regressed on threat and risk
         indicators. Items are kept up to the elbow of their cumulative weight.
      2. *Reasoning pattern.* There are four patterns built from threat and
         risk variable subsets. A classifier picks the pattern per respondent:
         random forest in the verbatim text, a depth-10 tree in one summary
         (unconfirmed).
      3. *Perception generation.* The LLM writes threat and risk perceptions
         with 1–5 scores. These are anchored to survey-derived scores through a
         knowledge base built from 70% of the data, retrieving the two most
         similar cases.
      4. *Two-stage CoT* (threat, then risk), then the stay or evacuate
         decision, plus error-memory retrieval (§3.3).

      There is no utility function or coefficients. "Theory" sets the prompt
      structure and the inputs, and the LLM does the weighting implicitly.
    - *Results:* on the combined data, FLARE with Claude-3.5 reaches 0.895
      accuracy, against 0.735 for RF and 0.697 for LR.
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

## 5. Comparisons of ML-informed and other behaviour models

These come from a further five searches (2026-12-09), again read through
abstracts and summaries only.

### 5a. Wildfire and hazard evacuation (prediction on survey data, no simulation)

- **Xu & Lovreglio (2023, *Fire Technology*).** This is the most direct
  wildfire comparison. Seven ML classifiers and logistic regression predict
  evacuate-or-stay for 270 Kincade Fire households. CART did best; that every ML
  model beat the logit is *not confirmed*. The sample is small.
  [Springer](https://link.springer.com/10.1007/s10694-023-01363-1),
  [companion report](https://hazards.colorado.edu/quick-response-report/modeling-evacuation-behavior-in-the-2019-kincade-fire-sonoma-county-california)
- **Sun, Huang & Zhao (2024, *Int. J. Disaster Risk Science*), hurricanes.** Here the
  counterpoint holds: an *enhanced*, interpretable logistic regression matches
  random forest while staying transparent.
  [Springer](https://link.springer.com/article/10.1007/s13753-024-00541-1)
- **FLARE (2025 preprint).** A behaviour-theory-guided LLM against
  theory-informed behavioural models on three wildfire surveys, with about 20%
  gains. It predicts binary evacuation only.
  [arXiv 2502.17701](https://arxiv.org/abs/2502.17701)
- **Regret vs utility.** On 2017 Southern California fire data, random-regret
  models did not clearly beat random-utility models, because attribute
  variation was limited.

### 5b. Inside a simulation (the comparison this project makes)

- **Departure-time models in traffic simulation (2024, *TRR*), hurricanes.** Swapping
  the decision model changed simulated outcomes: the MNL gave wider departure-time
  dispersion and worse congestion than cumulative prospect theory. The
  authors say it was not validated against real evacuations.
  [SAGE](https://journals.sagepub.com/doi/10.1177/03611981241245993)
- **Hurricane Irma, Miami-Dade (TU Delft thesis).** A survey-fitted MNL drives
  an ABM. The MNL alone predicts weakly (F1 0.57).
  [TU Delft](https://repository.tudelft.nl/file/File_b00886cb-c218-4999-8acb-e156f837c00d)
- **Land-use ABMs (Waterloo).** A modular ABM swaps in optimizing, stochastic
  and ML-based decision methods. Alternative methods produce "significantly
  divergent" land-use paths. ML was most accurate, but its robustness under
  uncertainty was untested.
  [UWSpace](https://uwspace.uwaterloo.ca/items/1e01d77e-8c72-4868-9e59-1ebf76dc9200),
  [related](https://libuwspaceprd02.uwaterloo.ca/handle/10012/4677?show=full)
- **Comparing Agent Based Learning Models of Land Use Decision Making.** An
  older comparison of learning rules for land-use agents.
  [Academia](https://www.academia.edu/10829709/Comparing_Agent_Based_Learning_Models_of_Land_Use_Decision_Making)

### 5c. Large benchmarks from transport (ML vs discrete choice vs LLM)

- **Hundreds of ML models against DCMs** (Wang, Mo, Zheng, Hess & Zhao, 2024,
  *Transportation Research Part B* 190).
  - Ensembles and deep learning beat the discrete choice family on prediction.
  - Dataset and context matter too: results improve with larger samples and fewer
    alternatives. (An earlier version of this review said they matter *more* than the
    model family; I could not confirm that.)
  - [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0191261524001851),
    [preprint](https://eprints.whiterose.ac.uk/id/eprint/218212/1/manuscript_empirical_benchmark.pdf)
- **Systematic review of 49 mode-choice studies** (2025).
  - The ML edge is real but often narrow.
  - DCMs keep the advantage for interpretation and policy analysis.
  - [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2590123025041866)
- **LLMs vs MNL for mode choice** (Nishida et al., 2025, *TRR*).
  - The abstract says the language model handles more varied sets of alternatives than
    the MNL.
  - *Not confirmed:* that GPT-4 matches or beats MNL on most datasets, and about 0.75 s
    per prediction.
  - [SAGE](https://journals.sagepub.com/doi/10.1177/03611981251352499)
  - Related: fine-tuned local LLMs for mode choice
    ([arXiv 2507.21432](https://arxiv.org/pdf/2507.21432)), and a 2026
    comparison of typed decision models with discrete choice, RL and chat-based LLMs.
    On the Swissmetro data the typed models were faster and cheaper, but less accurate
    than discrete choice and the best LLM
    ([arXiv 2611.22926](https://arxiv.org/abs/2611.22926), *preprint*).

### 5d. Reviews of ML for agent specification

- **Dehkordi, Lechner et al. (2023, *JASSS* 26(1):9).** A structured review of
  ML used to specify agent behaviour, with guidelines tied to modelling
  purpose. [JASSS](https://www.jasss.org/26/1/9.html)
- **Dahlke, Bogner et al. (2020, arXiv 2003.11985, *preprint*).** A systematic review of ML in and for ABMs.
  [arXiv](https://pdf.arxiv.org/pdf/2003.11985)
- **Heppenstall et al. (2021, *Geographical Analysis* 53(1); online 2020).** Agent behaviour rules
  remain the main open challenge, and ML is one way forward.
  [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7898830)
- **Earlier land-use reviews.** Optimization, imitation, heuristics, classifier
  systems and genetic algorithms all appear as decision methods in ABMs. Direct
  comparisons between them are rare.

### Takeaways

1. On survey data, ML usually beats logit on prediction, but by small margins.
   A well-specified logit often closes the gap, and data and context matter too.
   This is consistent with our M5 result: MNL and GBT both recover the truth's
   signs, and MNL does better on the stylized facts.
2. Comparisons *inside a running ABM* are rare. The few that exist show that
   swapping the decision model changes outcomes materially, and none checks the
   results against a known truth.
3. I found no study that puts rules, discrete-choice, ML, LLM and RL agents in
   the same world under common random numbers. That full comparison is this
   project's contribution.
4. A good accuracy score does not imply behaviour that makes sense for policy
   analysis. This is the argument for judging backends on sign recovery and
   stylized facts, not only predictive scores.

## 6. FLARE's "RL" next to traditional ABM decision rules

This is a synthesis from general knowledge of the field plus the sources above.
No new searches were run for it.

**Rules most often used in traditional wildfire and evacuation ABMs:**

| Decision | Typical rule | Where the numbers come from |
|---|---|---|
| Evacuate or stay | Threshold on cues or warning level, often PADM-inspired, or a probability from a survey-fitted logit, sometimes with a peer-effect term | Surveys or expert judgement |
| When to leave | A departure-time ("response") curve, e.g. Rayleigh, Weibull or an S-curve, or a fixed delay after a warning | Past evacuations, surveys |
| Route and destination | Shortest or fastest path, the familiar route, the nearest exit or shelter, rerouting when a road closes | Network data, assumptions |
| Mitigation (multi-year) | Expected-utility or cost-benefit rules, heuristics such as "treat if a neighbour did or a fire came close", or a survey-fitted logit | Surveys (e.g. Olsen et al. 2017) |
| Emotion and contagion | Opinion dynamics, fuzzy cognitive maps, BDI architectures | Theory |
| Learning across years | Simple reinforcement rules (Bush–Mosteller, Roth–Erev, EWA), imitating successful neighbours, or a risk perception that rises after a fire and decays | Theory, occasionally calibrated |

**Comparison:**

| | Traditional ABM rules | FLARE "memory-based RL" | Conventional RL (spec M7) |
|---|---|---|---|
| What is learned | Usually nothing, or one propensity number per action | A store of past wrong predictions, retrieved as prompt examples | Policy-network weights |
| Learns from | Payoffs inside the simulation (if any learning) | Survey ground truth, offline | Simulated reward over millions of steps |
| Aim | Descriptive, plausible behaviour | Descriptive: predict what respondents did | Normative: what is optimal |
| Runs inside a simulation | Yes | No; prediction on survey rows | Yes |
| Decisions covered | Go or stay, timing, route, mitigation | Go or stay only | Whatever the environment exposes |
| Interpretable | Fully: parameters and rules | Partly: rationales and retrieved cases, but the LLM is opaque | Poorly |
| Cost per decision | Microseconds | Seconds plus API cost; several LLM calls | Milliseconds once trained; training is expensive |
| Reproducible | Yes, seeded | Weak with hosted models; prompts and memory can be logged | Seeded, but varies across training seeds |
| Main weakness | Hand-set or thinly calibrated rules; little feedback | No dynamics, no interaction, binary only | Reward-driven, not behavioural |

**Takeaways:**
1. FLARE's "RL" and the learning rules in traditional ABMs are not the same
   kind of thing.
   - Bush–Mosteller and Roth–Erev agents update action propensities from
     payoffs they experience *in the simulation*. This is closer to real RL,
     and to how residents learn from fire seasons.
   - FLARE improves a *predictor* offline by remembering its mistakes against
     survey answers. It is a calibration device, not a model of how agents
     learn.
2. FLARE is best read as a competitor to the *calibration step*, i.e. the
   survey logit that sets traditional ABM rule parameters. It is not a
   replacement for the agent rules. Its gain over LR, RF and HCM is a gain in
   predicting a single static choice.
3. Dropping FLARE into an ABM would need:
   - timing and route outputs;
   - cues that change over time;
   - interaction between agents;
   - a way to keep the error memory from leaking the evaluation data.

   None of these is in the paper.
4. The project's backends span this range:
   - `rules` is the traditional threshold and delay style: Protection Motivation Theory thresholds for mitigation, and a PADM cue threshold plus a geometric delay for evacuation.
   - `behavioral` is the survey-logit calibration route.
   - `llm` is the closest relative of FLARE, but without error memory: it is
     zero-shot, cached and seeded.
   - M7 is conventional RL.

   A Roth–Erev or Bush–Mosteller learning-rules variant would fill the one gap:
   cheap, descriptive, in-simulation learning across years.
