import gymnasium as gym
from stable_baselines3 import DQN
import os

# 1. Create the Physics Environment
env = gym.make("CartPole-v1", render_mode="rgb_array")

# 2. Define the Agent (Deep Q-Network)
model = DQN(
    "MlpPolicy", 
    env, 
    verbose=1,
    learning_rate=0.001,
    buffer_size=10000,
    exploration_fraction=0.1
)

# 3. Train
print("Training Agent... (This takes about 30 seconds)")
model.learn(total_timesteps=10000)

# 4. Save
model.save("dqn_cartpole")

# 5. Test
print("Testing Agent...")
obs, _ = env.reset()
for i in range(100):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, _ = env.reset()

print("Done! The agent can now balance the pole.")