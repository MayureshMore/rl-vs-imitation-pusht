# Interview prep

Outlines, not scripts. Everyone should be able to answer all five at a high level; answer your own
workstream in depth, and say "team of 3; I owned X" (CLAUDE.md section 10). Replace every X with a
number from `results/SUMMARY.md` or a plot.

## 1. Why did RL need so many more steps than imitation learning?

- Push-T's reward is coverage of the goal. It's 0 until the T overlaps the target, so random
  pushing rarely sees any signal. The demos show the whole skill from the first frame.
- Contact-rich control: the agent has to get behind the T and push through it; small pushes in the
  wrong spot rotate it the wrong way. RL has to discover that from trial and error.
- The env pays up to 1 per step and ends the episode at 95%, so with gamma = 0.99, finishing is
  worth less than hovering just below the threshold (see docs/failure_analysis.md). Did the runs
  show it? Partly. SAC held the T at an average max reward of 0.67-0.83 with 0% success at 1M, but
  a success bonus only lifted it to 2%: SAC rarely succeeded during training, so reaching the bar,
  not the incentive, was the bottleneck.
- Numbers: Diffusion Policy reached X% with X demos (X GPU-hours); SAC didn't reach the bar in 1M
  env steps (0/50 for all 3 seeds, about 2.4 train hours each on the laptop); PPO was still at 0/50 after 5M.
- Caveat to say out loud: RL saw keypoints, Diffusion saw images. `diffusion_keypoints` reached X%,
  so the gap is (or isn't) about the observation.

## 2. Why 3 seeds, and how different were they?

- RL outcomes depend on early random exploration: one lucky early push into the goal can decide
  whether a run takes off. One seed can't separate the method from luck.
- Mine: SAC seeds all ended at 0% success, so the spread shows in coverage instead: average max
  reward 0.67 / 0.83 / 0.83. PPO ended at 0% for all three. Point to `plots/sac_hover.png` and
  `plots/ppo_exploration.png`.
- 50 eval episodes also carry ±~13 points of sampling noise around 50-65%, so I compare seed means
  and look at the spread across seeds, not single runs.
- If a seed never learned: SAC seed 0 never succeeded once in 1M training steps and stopped lower
  (0.67). All three PPO seeds stopped exploring (action spread 0.60 to 0.04-0.10) before they found
  the reward. Both point to exploration: SAC rarely reached the bar during training, and PPO's
  spread collapsed first. That isn't shown to be the cause: PPO ran with `ent_coef: 0.0` and I
  didn't try an entropy bonus, so a PPO run with one would test it.

## 3. When would you choose RL over imitation learning for a real robot?

- IL when demos are cheap and the task is easy to show: teleop a few hundred episodes; no reward
  design, no unsafe exploration on hardware.
- RL when demos are hard to get or can't reach the needed precision (here, 97% of the human demos
  ended below the 95% success line and the policy still had to beat them), when there's an
  accurate simulator, and the reward is easy to compute (sim-to-real).
- Hybrid in practice: start from demos (BC or a demo-seeded buffer), fine-tune with RL. Mine: BC
  then SAC lost the BC policy within 50k steps (the critic, trained on little data, pulled the actor
  off it); demos in every SAC batch reached plain SAC's 1M-step coverage before 400k steps, but still
  didn't finish more often, because none of the demo transitions is a success.
- Real-robot costs: resets, safety, wear. Env steps here are free; on hardware they aren't.

## 4. What does Diffusion Policy do differently from plain behaviour cloning?

- Plain BC regresses one action per observation with MSE. When demos solve a situation two ways
  (around the T on the left or the right), MSE learns the average: straight into the block.
- Diffusion Policy learns the action distribution with a denoising model: start from noise and
  refine it over K steps into an action sequence, conditioned on the last 2 observations. It can
  represent several modes and commits to one.
- It predicts a chunk (horizon 16) and executes 8 before replanning: smoother, and less prone to
  dithering between modes from step to step.
- Cost: K = 100 denoising passes per chunk at inference, so it's slower to run.
- Mine: plain BC on keypoints reached X% vs `diffusion_keypoints` X% on the same 206 demos and
  observations; the BC failure GIF shows ...

## 5. How does UCB decide where to spend the training budget?

- Each reward-shaping variant is an arm with its own SAC learner. A pull = train it for 50k env
  steps, then score it on validation seeds (never the test seeds).
- Score of arm i = its latest validation score + c · sqrt(2 ln t / n_i). The bonus is large for
  arms pulled rarely, so every arm gets tried; it shrinks as an arm gets pulled, so the budget
  moves to the arm that keeps scoring best.
- Same rule as in MM's SDN paper, which used LinUCB (context = link state). Here there's no context,
  so it's plain UCB1.
- Two choices I had to make: "latest score" instead of the mean, because learning curves rise;
  and c = 0.5 instead of the textbook 1, because with 20 pulls c = 1 spreads the budget almost
  evenly, and c = 0.2 sometimes starves the best arm (tests/test_ucb.py simulates both).
- Result: UCB's best arm matched the even split's final validation score after X% of the budget
  (`results/SUMMARY.md`); it put most of its 20 pulls on one shaping arm in every seed (`reach` or
  `reach_goal`). On the test seeds both stayed near 0% success: shaping gets SAC closer, not over.
