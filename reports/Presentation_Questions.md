# Questions

Primary scope: Deep Learning and Reinforcement Learning, based on the supplied syllabus photos. Questions 37-40 compare the project with concepts from Unsupervised Learning and Recommendation Systems; those methods are not implemented here.

Slide numbers refer to the current 25-slide [Project_Presentation.pptx](./Project_Presentation.pptx), including backup slides. PDF line numbers count non-empty lines across pages using `pypdf 6.21.4`, `extract_text(extraction_mode="layout", layout_mode_space_vertically=False)`; they are extracted-text references, not native PDF line numbers. Page numbers are included for navigation; page 2 contains no extractable text. "Context only" marks a reference that does not directly discuss that exact choice.

## 1. Why did we choose a feedforward artificial neural network (ANN) instead of a recurrent neural network (RNN), even though a student's learning happens sequentially?

Reference: [Project_Presentation.pptx:8](./Project_Presentation.pptx) | [src/ann_models.py:102 - build_ann_model()](../src/ann_models.py#L102) | [Project_Report.pdf:16 (page 1)](./Project_Report.pdf#page=1); [Project_Report.md:27](./Project_Report.md#L27)
> # space to fill out answer

## 2. Would Long Short-Term Memory (LSTM) or Gated Recurrent Unit (GRU) models become more suitable if we recorded the full sequence of quiz answers? Does our current input contain an ordered history, or only summary features?

Reference: [Project_Presentation.pptx:6](./Project_Presentation.pptx) (context only) | [src/config.py:81](../src/config.py#L81); [src/ann_models.py:74 - load_and_preprocess_data()](../src/ann_models.py#L74) | [Project_Report.pdf:16 (page 1)](./Project_Report.pdf#page=1) (context only); [Project_Report.md:27](./Project_Report.md#L27)
> # space to fill out answer

## 3. We studied networks for image data too. Why did we use Dense layers rather than a convolutional neural network (CNN), and what structure in the input would justify convolution?

Reference: [Project_Presentation.pptx:8](./Project_Presentation.pptx) | [src/ann_models.py:102 - build_ann_model()](../src/ann_models.py#L102) | [Project_Report.pdf:16 (page 1)](./Project_Report.pdf#page=1) (context only); [Project_Report.md:27](./Project_Report.md#L27)
> # space to fill out answer

## 4. Why explore a deep neural network (DNN) when the simpler multi-layer perceptron (MLP) achieved 87.08% test accuracy, compared with 86.50% for the regularized DNN? What would justify the extra depth?

Reference: [Project_Presentation.pptx:15](./Project_Presentation.pptx) | [src/ann_models.py:215 - run_ann_experiments()](../src/ann_models.py#L215) | [Project_Report.pdf:27 (page 1)](./Project_Report.pdf#page=1); [Project_Report.pdf:29 (page 1)](./Project_Report.pdf#page=1)
> # space to fill out answer

## 5. Why were these 11 input features chosen? What evidence would show that each feature helps, especially when average and minimum prerequisite mastery can contain overlapping information?

Reference: [Project_Presentation.pptx:5](./Project_Presentation.pptx) | [src/config.py:81](../src/config.py#L81); [src/ann_models.py:74 - load_and_preprocess_data()](../src/ann_models.py#L74) | [Project_Report.pdf:16 (page 1)](./Project_Report.pdf#page=1) (context only); [Project_Report.md:42](./Project_Report.md#L42)
> # space to fill out answer

## 6. Why convert the generated success probability into three outcome tiers using 0.35 and 0.65 thresholds, rather than predict the probability directly or use a binary pass label? Does a "High" outcome tier mean the same thing as reaching 80% curriculum mastery?

Reference: [Project_Presentation.pptx:5](./Project_Presentation.pptx); [Project_Presentation.pptx:12](./Project_Presentation.pptx) | [data/generate_dataset.py:88 - generate_interactions()](../data/generate_dataset.py#L88); [src/config.py:96](../src/config.py#L96) | [Project_Report.pdf:16 (page 1)](./Project_Report.pdf#page=1); [Project_Report.pdf:33 (page 3)](./Project_Report.pdf#page=3)
> # space to fill out answer

## 7. Why use 8,000 artificial interactions and 1,000 generated learner profiles instead of real student records? How were the labels produced, and what can an experiment on these records legitimately demonstrate?

Reference: [Project_Presentation.pptx:5](./Project_Presentation.pptx) | [data/generate_dataset.py:27 - generate_interactions()](../data/generate_dataset.py#L27); [data/generate_dataset.py:114 - generate_learner_profiles()](../data/generate_dataset.py#L114) | [Project_Report.pdf:41 (page 3)](./Project_Report.pdf#page=3) (context only); [Project_Report.md:40](./Project_Report.md#L40)
> # space to fill out answer

## 8. Why use a stratified 70/15/15 training, validation and test split? If future data contains repeated interactions from the same student, would splitting by student or by time be safer than randomly splitting rows?

Reference: [Project_Presentation.pptx:5](./Project_Presentation.pptx) | [src/ann_models.py:77 - load_and_preprocess_data()](../src/ann_models.py#L77) | [Project_Report.pdf:24 (page 1)](./Project_Report.pdf#page=1) (context only); [Project_Report.md:44](./Project_Report.md#L44)
> # space to fill out answer

## 9. Why standardize the features with StandardScaler instead of scaling everything to 0-1? Why must the scaler be fitted only on training data, and how is the same transformation used during simulation?

Reference: [Project_Presentation.pptx:5](./Project_Presentation.pptx) (context only) | [src/ann_models.py:85 - load_and_preprocess_data()](../src/ann_models.py#L85); [src/ann_models.py:188 - predict_topic_readiness()](../src/ann_models.py#L188) | [Project_Report.pdf:24 (page 1)](./Project_Report.pdf#page=1) (context only); [Project_Report.md:44](./Project_Report.md#L44)
> # space to fill out answer

## 10. Why choose Rectified Linear Unit (ReLU) rather than Tanh for hidden layers? How would their behavior affect gradient flow, and what did our comparison actually show?

Reference: [Project_Presentation.pptx:8](./Project_Presentation.pptx); [Project_Presentation.pptx:11](./Project_Presentation.pptx) | [src/ann_models.py:108 - build_ann_model()](../src/ann_models.py#L108); [src/ann_models.py:290 - run_ann_experiments()](../src/ann_models.py#L290) | [Project_Report.pdf:16 (page 1)](./Project_Report.pdf#page=1)
> # space to fill out answer

## 11. Why use Softmax with sparse categorical cross-entropy instead of Sigmoid with binary cross-entropy or a regression loss? What assumptions does this make about the three outcome classes and their labels?

Reference: [Project_Presentation.pptx:8](./Project_Presentation.pptx); [Project_Presentation.pptx:9](./Project_Presentation.pptx) | [src/ann_models.py:120 - build_ann_model()](../src/ann_models.py#L120); [src/ann_models.py:74 - load_and_preprocess_data()](../src/ann_models.py#L74) | [Project_Report.pdf:16 (page 1)](./Project_Report.pdf#page=1)
> # space to fill out answer

## 12. Why compare Stochastic Gradient Descent (SGD) at learning rate 0.01 with Adam at 0.001? Can the performance difference be attributed only to the optimizer when other settings also differ, and how would we isolate its effect?

Reference: [Project_Presentation.pptx:9](./Project_Presentation.pptx) | [src/ann_models.py:124 - build_ann_model()](../src/ann_models.py#L124); [src/ann_models.py:226 - run_ann_experiments()](../src/ann_models.py#L226) | [Project_Report.pdf:26 (page 1)](./Project_Report.pdf#page=1); [Project_Report.pdf:27 (page 1)](./Project_Report.pdf#page=1)
> # space to fill out answer

## 13. Why use He Normal initialization rather than Glorot Uniform? How should initialization match the activation function, and what evidence would distinguish poor initialization from overfitting?

Reference: [Project_Presentation.pptx:10](./Project_Presentation.pptx) | [src/ann_models.py:108 - build_ann_model()](../src/ann_models.py#L108) | [Project_Report.pdf:18 (page 1)](./Project_Report.pdf#page=1)
> # space to fill out answer

## 14. Why use both batch normalization and dropout? Why is the order Dense -> normalization -> activation -> dropout, and what separate experiments would show which change actually helped?

Reference: [Project_Presentation.pptx:10](./Project_Presentation.pptx) | [src/ann_models.py:114 - build_ann_model()](../src/ann_models.py#L114) | [Project_Report.pdf:18 (page 1)](./Project_Report.pdf#page=1); [Project_Report.pdf:29 (page 1)](./Project_Report.pdf#page=1)
> # space to fill out answer

## 15. What evidence in the training and validation curves supports the claim of overfitting? Why does reducing the accuracy gap from 11.92% to 0.40% not, by itself, prove that a model is better?

Reference: [Project_Presentation.pptx:10](./Project_Presentation.pptx); [Project_Presentation.pptx:15](./Project_Presentation.pptx) | [src/ann_models.py:164 - train_and_evaluate_model()](../src/ann_models.py#L164) | [Project_Report.pdf:28 (page 1)](./Project_Report.pdf#page=1); [Project_Report.pdf:29 (page 1)](./Project_Report.pdf#page=1)
> # space to fill out answer

## 16. Why use fixed epoch counts and batch size 32 instead of stopping when validation performance stops improving? Are the tested weights from the final epoch or the best validation epoch?

Reference: [Project_Presentation.pptx:9](./Project_Presentation.pptx); [Project_Presentation.pptx:11](./Project_Presentation.pptx) | [src/ann_models.py:142 - train_and_evaluate_model()](../src/ann_models.py#L142) | [Project_Report.pdf:24 (page 1)](./Project_Report.pdf#page=1) (context only)
> # space to fill out answer

## 17. Why report accuracy and macro-averaged F1 score? Could accuracy hide weak predictions for the smallest outcome group, and what should we examine in the confusion matrix?

Reference: [Project_Presentation.pptx:15](./Project_Presentation.pptx) | [src/ann_models.py:151 - train_and_evaluate_model()](../src/ann_models.py#L151) | [Project_Report.pdf:25 (page 1)](./Project_Report.pdf#page=1); [Project_Report.md:43](./Project_Report.md#L43)
> # space to fill out answer

## 18. Which model is actually saved as tuned_ann_mastery_model.keras: a tuned DNN or a baseline MLP? Why does the selection code use core-model test macro-F1 rather than validation performance, and can we still treat that test set as an untouched final evaluation?

Reference: [Project_Presentation.pptx:11](./Project_Presentation.pptx); [Project_Presentation.pptx:15](./Project_Presentation.pptx) | [src/ann_models.py:306 - run_ann_experiments()](../src/ann_models.py#L306) | [Project_Report.pdf:11 (page 1)](./Project_Report.pdf#page=1); [Project_Report.pdf:27 (page 1)](./Project_Report.pdf#page=1)
> # space to fill out answer

## 19. Why convert the three class probabilities into readiness using weights 0.15, 0.55 and 0.95? Is this score a measured probability of passing, or a weighted score, and how would we justify or calibrate those weights?

Reference: [Project_Presentation.pptx:6](./Project_Presentation.pptx) | [src/ann_models.py:188 - predict_topic_readiness()](../src/ann_models.py#L188) | [Project_Report.pdf:11 (page 1)](./Project_Report.pdf#page=1) (context only); [Project_Report.md:63](./Project_Report.md#L63)
> # space to fill out answer

## 20. Why add reinforcement learning (RL) instead of always choosing the topic with the highest ANN readiness? What comparison with an ANN-only planner or constant-readiness simulator would demonstrate the benefit of combining the two?

Reference: [Project_Presentation.pptx:2](./Project_Presentation.pptx); [Project_Presentation.pptx:6](./Project_Presentation.pptx) | [src/learning_env.py:195 - AdaptiveLearningPathEnv.step()](../src/learning_env.py#L195); [src/rl_agents.py:131 - train_tabular_q_learning()](../src/rl_agents.py#L131) | [Project_Report.pdf:9 (page 1)](./Project_Report.pdf#page=1)
> # space to fill out answer

## 21. What makes this problem a Markov Decision Process (MDP), rather than ordinary classification? Identify the state, actions, transition mechanism, reward and discount factor in the actual code, and explain what one step represents.

Reference: [Project_Presentation.pptx:12](./Project_Presentation.pptx) | [src/learning_env.py:73 - AdaptiveLearningPathEnv.__init__()](../src/learning_env.py#L73); [src/learning_env.py:195 - AdaptiveLearningPathEnv.step()](../src/learning_env.py#L195) | [Project_Report.pdf:31 (page 3)](./Project_Report.pdf#page=3)
> # space to fill out answer

## 22. Why reduce continuous mastery to three bins per topic, producing 729 states, instead of using the full observation? Which parts of the 13-value observation does the Q-table actually use, and what information is lost?

Reference: [Project_Presentation.pptx:6](./Project_Presentation.pptx); [Project_Presentation.pptx:12](./Project_Presentation.pptx) | [src/learning_env.py:49 - encode_discrete_state()](../src/learning_env.py#L49); [src/learning_env.py:158 - AdaptiveLearningPathEnv.get_discrete_state()](../src/learning_env.py#L158); [src/rl_agents.py:131 - train_tabular_q_learning()](../src/rl_agents.py#L131) | [Project_Report.pdf:33 (page 3)](./Project_Report.pdf#page=3)
> # space to fill out answer

## 23. Why make an action a combination of topic and study/practice mode, giving 12 choices, rather than only selecting a topic? Given the simulator's different gain formulas, when would studying a concept be preferable to practising it?

Reference: [Project_Presentation.pptx:12](./Project_Presentation.pptx) | [src/config.py:76](../src/config.py#L76); [src/learning_env.py:195 - AdaptiveLearningPathEnv.step()](../src/learning_env.py#L195) | [Project_Report.pdf:32 (page 3)](./Project_Report.pdf#page=3)
> # space to fill out answer

## 24. Why choose this prerequisite graph, a 0.60 prerequisite threshold, a 0.80 mastery threshold and a 25-step limit? Why penalize an unavailable topic instead of removing it from the allowed actions, and how sensitive are the results to these choices?

Reference: [Project_Presentation.pptx:5](./Project_Presentation.pptx); [Project_Presentation.pptx:12](./Project_Presentation.pptx) | [src/config.py:30](../src/config.py#L30); [src/config.py:96](../src/config.py#L96); [src/learning_env.py:195 - AdaptiveLearningPathEnv.step()](../src/learning_env.py#L195) | [Project_Report.pdf:31 (page 3)](./Project_Report.pdf#page=3); [Project_Report.md:71](./Project_Report.md#L71)
> # space to fill out answer

## 25. Why use 3.2 times mastery gain, a 0.05 step cost, a 0.25 prerequisite penalty, a 0.18 repeat penalty and a 5.0 completion bonus? Could these weights encourage a short simulated path at the expense of actual understanding?

Reference: [Project_Presentation.pptx:12](./Project_Presentation.pptx) | [src/learning_env.py:237 - AdaptiveLearningPathEnv.step()](../src/learning_env.py#L237) | [Project_Report.pdf:30 (page 3)](./Project_Report.pdf#page=3) (context only); [Project_Report.md:71](./Project_Report.md#L71)
> # space to fill out answer

## 26. Is the binned mastery state truly Markov when transitions also depend on the learner's pace, exact mastery values and quiz-attempt counts? Can two learners with the same Q-table state receive different outcomes, and what would that mean for personalization?

Reference: [Project_Presentation.pptx:12](./Project_Presentation.pptx) | [src/learning_env.py:158 - AdaptiveLearningPathEnv.get_discrete_state()](../src/learning_env.py#L158); [src/learning_env.py:195 - AdaptiveLearningPathEnv.step()](../src/learning_env.py#L195) | [Project_Report.pdf:33 (page 3)](./Project_Report.pdf#page=3) (context only)
> # space to fill out answer

## 27. Why compare value iteration with model-free Q-learning? Does the transition model built for value iteration exactly match the stochastic simulator, and is "exact" optimality a claim about that approximation or about the original learning environment?

Reference: [Project_Presentation.pptx:13](./Project_Presentation.pptx); [Project_Presentation.pptx:14](./Project_Presentation.pptx) | [src/learning_env.py:268 - build_tabular_mdp_model()](../src/learning_env.py#L268); [src/rl_agents.py:92 - train_value_iteration()](../src/rl_agents.py#L92) | [Project_Report.pdf:20 (page 1)](./Project_Report.pdf#page=1); [Project_Report.pdf:22 (page 1)](./Project_Report.pdf#page=1)
> # space to fill out answer

## 28. Explain the Q-learning update in our code. Why use the maximum next-state action value, learning rate alpha = 0.15 and discount gamma = 0.95? How should the target differ when the curriculum is completed versus when the step limit is reached?

Reference: [Project_Presentation.pptx:14](./Project_Presentation.pptx) | [src/rl_agents.py:35](../src/rl_agents.py#L35); [src/rl_agents.py:131 - train_tabular_q_learning()](../src/rl_agents.py#L131) | [Project_Report.pdf:22 (page 1)](./Project_Report.pdf#page=1); [Project_Report.pdf:33 (page 3)](./Project_Report.pdf#page=3)
> # space to fill out answer

## 29. Our supplied syllabus includes policy gradients, but the report labels them "uncovered". Is that based on class progress or a deliberate project scope, and why did we choose Q-learning rather than a policy-gradient method?

Reference: [Project_Presentation.pptx:20](./Project_Presentation.pptx) | [src/rl_agents.py:131 - train_tabular_q_learning()](../src/rl_agents.py#L131) | [Project_Report.pdf:10 (page 1)](./Project_Report.pdf#page=1) (context only); [Project_Report.md:13](./Project_Report.md#L13); [Project_Report.md:101](./Project_Report.md#L101)
> # space to fill out answer

## 30. Why defer a Deep Q-Network (DQN) to future work? How would its neural network differ from our current readiness classifier, and what happens to the Q-table size when the curriculum grows from six topics to twenty?

Reference: [Project_Presentation.pptx:20](./Project_Presentation.pptx) | [src/learning_env.py:49 - encode_discrete_state()](../src/learning_env.py#L49); [src/rl_agents.py:131 - train_tabular_q_learning()](../src/rl_agents.py#L131) | [Project_Report.pdf:45 (page 3)](./Project_Report.pdf#page=3)
> # space to fill out answer

## 31. Why use epsilon-greedy exploration, compare fixed epsilon 0.20 with decay from 1.0 to 0.05, and train for 1,800 episodes? What evidence would establish sufficient exploration and convergence beyond a rising reward or average-Q curve?

Reference: [Project_Presentation.pptx:13](./Project_Presentation.pptx); [Project_Presentation.pptx:16](./Project_Presentation.pptx) | [src/rl_agents.py:35](../src/rl_agents.py#L35); [src/rl_agents.py:131 - train_tabular_q_learning()](../src/rl_agents.py#L131) | [Project_Report.pdf:21 (page 1)](./Project_Report.pdf#page=1); [Project_Report.pdf:23 (page 1)](./Project_Report.pdf#page=1)
> # space to fill out answer

## 32. Value iteration completed the curriculum in 10.30 steps, versus 11.27 for decaying-epsilon Q-learning. Why recommend Q-learning when another evaluated method was faster, and when is the known-transition-model assumption realistic?

Reference: [Project_Presentation.pptx:17](./Project_Presentation.pptx) | [src/rl_agents.py:92 - train_value_iteration()](../src/rl_agents.py#L92); [src/rl_agents.py:131 - train_tabular_q_learning()](../src/rl_agents.py#L131) | [Project_Report.pdf:37 (page 3)](./Project_Report.pdf#page=3); [Project_Report.pdf:39 (page 3)](./Project_Report.pdf#page=3)
> # space to fill out answer

## 33. Why use random and prerequisite-aware heuristic policies as baselines, and how fair is random selection across all 12 actions? Would a prerequisite-safe random baseline be stronger, and how are the same held-out learners and random seeds used for comparison?

Reference: [Project_Presentation.pptx:17](./Project_Presentation.pptx) | [src/rl_agents.py:54 - select_random_action()](../src/rl_agents.py#L54); [src/rl_agents.py:213 - evaluate_policy()](../src/rl_agents.py#L213); [src/train_and_evaluate.py:51 - run_rl_experiments()](../src/train_and_evaluate.py#L51) | [Project_Report.pdf:35 (page 3)](./Project_Report.pdf#page=3); [Project_Report.pdf:36 (page 3)](./Project_Report.pdf#page=3)
> # space to fill out answer

## 34. Decaying epsilon has higher mean return, but fixed epsilon uses fewer steps and has fewer prerequisite violations; both reach 100% completion. Why call decay better, which metric matters most, and would the small differences persist across multiple training seeds?

Reference: [Project_Presentation.pptx:16](./Project_Presentation.pptx); [Project_Presentation.pptx:17](./Project_Presentation.pptx) | [src/rl_agents.py:213 - evaluate_policy()](../src/rl_agents.py#L213) | [Project_Report.pdf:38 (page 3)](./Project_Report.pdf#page=3); [Project_Report.pdf:39 (page 3)](./Project_Report.pdf#page=3)
> # space to fill out answer

## 35. Does "100% completion" mean students actually passed quizzes, or that simulated mastery crossed a threshold? How might the hand-written gain formulas bias this result, and what real-world experiment would be needed before claiming improved learning?

Reference: [Project_Presentation.pptx:17](./Project_Presentation.pptx); [Project_Presentation.pptx:20](./Project_Presentation.pptx) | [src/learning_env.py:195 - AdaptiveLearningPathEnv.step()](../src/learning_env.py#L195); [src/rl_agents.py:213 - evaluate_policy()](../src/rl_agents.py#L213) | [Project_Report.pdf:12 (page 1)](./Project_Report.pdf#page=1); [Project_Report.md:102](./Project_Report.md#L102)
> # space to fill out answer

## 36. Does the "live" browser demo collect real quiz answers and update the learner model, or run a simulation using saved models and policies? If the ANN is retrained in the interface, when must the RL policies be rebuilt to keep the system consistent?

Reference: [Project_Presentation.pptx:18](./Project_Presentation.pptx); [Project_Presentation.pptx:24](./Project_Presentation.pptx) | [gui/server.py:194 - DemoHandler.do_POST()](../gui/server.py#L194); [src/rl_agents.py:258 - rollout_single_learner()](../src/rl_agents.py#L258) | [Project_Report.pdf:43 (page 3)](./Project_Report.pdf#page=3); [Project_Report.pdf:44 (page 3)](./Project_Report.pdf#page=3)
> # space to fill out answer

## 37. Why use RL for this recommendation problem rather than popularity-based, content-based or collaborative filtering from our other subject? What changes when a recommendation affects the student's future knowledge, rather than only predicting a preference?

Reference: [Project_Presentation.pptx:2](./Project_Presentation.pptx) (context only; filtering alternatives are not covered) | [src/rl_agents.py:131 - train_tabular_q_learning()](../src/rl_agents.py#L131) | [Project_Report.pdf:9 (page 1)](./Project_Report.pdf#page=1) (context only)
> # space to fill out answer

## 38. Why define five learner archetypes by hand instead of finding groups using K-means, hierarchical clustering or density-based clustering? Would those groups replace the path planner, or help it choose defaults for a new learner, and how would we evaluate the groups?

Reference: [Project_Presentation.pptx:5](./Project_Presentation.pptx) (context only; clustering is not covered) | [data/generate_dataset.py:114 - generate_learner_profiles()](../data/generate_dataset.py#L114) | [Project_Report.pdf:41 (page 3)](./Project_Report.pdf#page=3) (context only); [Project_Report.md:46](./Project_Report.md#L46)
> # space to fill out answer

## 39. Why not use Principal Component Analysis (PCA) or Singular Value Decomposition (SVD) before the ANN? With only 11 features, what problem would dimensionality reduction solve, and how would we preserve interpretable topic mastery and prerequisite checks?

Reference: [Project_Presentation.pptx:6](./Project_Presentation.pptx) (context only; dimensionality reduction is not covered) | [src/config.py:81](../src/config.py#L81); [src/ann_models.py:74 - load_and_preprocess_data()](../src/ann_models.py#L74); [src/learning_env.py:195 - AdaptiveLearningPathEnv.step()](../src/learning_env.py#L195) | [Project_Report.pdf:16 (page 1)](./Project_Report.pdf#page=1); [Project_Report.pdf:31 (page 3)](./Project_Report.pdf#page=3) (context only)
> # space to fill out answer

## 40. Could association-rule mining with Apriori or Frequent Pattern Growth (FP-Growth) discover useful topic sequences instead of using our hand-written prerequisite graph? How would we distinguish a frequent association from a genuine learning prerequisite?

Reference: [Project_Presentation.pptx:5](./Project_Presentation.pptx) (context only; association-rule mining is not covered) | [src/config.py:30](../src/config.py#L30); [src/learning_env.py:195 - AdaptiveLearningPathEnv.step()](../src/learning_env.py#L195) | [Project_Report.pdf:31 (page 3)](./Project_Report.pdf#page=3) (context only)
> # space to fill out answer
