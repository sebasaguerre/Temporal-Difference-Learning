import numpy as np
from collections import defaultdict
from tqdm import tqdm as _tqdm

def tqdm(*args, **kwargs):
    return _tqdm(*args, **kwargs, mininterval=1)  # Safety, do not overflow buffer

class EpsilonGreedyPolicy(object):
    """
    A simple epsilon greedy policy.
    """
    def __init__(self, Q, epsilon):
        self.Q = Q
        self.epsilon = epsilon
        self.rng = np.random.default_rng()
    
    def sample_action(self, state):
        """
        This method takes a state as input and returns an action sampled from this policy.  

        Args:
            state: current state

        Returns:
            An action (int).
        """
        
        # sample random probability
        p = self.rng.uniform()

        # select random action or be greedy
        if self.epsilon >= 1 - p:
            action = self.rng.choice([x for x in range(len(self.Q[state]))])
        else:
            action = np.argmax(self.Q[state])
        
        return action

def sarsa(env, policy, Q, num_episodes, discount_factor=1.0, alpha=0.5):
    """
    SARSA algorithm: On-policy TD control. Finds the optimal epsilon-greedy policy.
    
    Args:
        env: OpenAI environment.
        policy: A policy which allows us to sample actions with its sample_action method.
        Q: Q value function, numpy array Q[s,a] -> state-action value.
        num_episodes: Number of episodes to run for.
        discount_factor: Gamma discount factor.
        alpha: TD learning rate.
        
    Returns:
        A tuple (Q, stats).
        Q is a numpy array Q[s,a] -> state-action value.
        stats is a list of tuples giving the episode lengths and returns.
    """
    
    # Keeps track of useful statistics
    stats = []
    
    for i_episode in tqdm(range(num_episodes)):
        # statistics
        i = 0 
        R = 0 
        
        # reset enviorment/get inital state and action
        state = env.reset()
        action = policy.sample_action(state)
        done = False 

        # run episode 
        while not done: 

            # take  step in env
            next_state, reward, done, _ = env.step(action)

            # select next action
            next_action = policy.sample_action(next_state)

            # update statistics 
            i+= 1
            R += reward 

            # TD update rule 
            Q[state, action] +=  alpha * (reward + discount_factor * Q[next_state, next_action] - Q[state, action])

            # state-action assignment
            state, action = next_state, next_action
        
        # save episode stats
        stats.append((i, R))
        
    episode_lengths, episode_returns = zip(*stats)
    return Q, (episode_lengths, episode_returns)

def q_learning(env, policy, Q, num_episodes, discount_factor=1.0, alpha=0.5):
    """
    Q-Learning algorithm: Off-policy TD control. Finds the optimal greedy policy
    while following an epsilon-greedy policy
    
    Args:
        env: OpenAI environment.
        policy: A behavior policy which allows us to sample actions with its sample_action method.
        Q: Q value function
        num_episodes: Number of episodes to run for.
        discount_factor: Gamma discount factor.
        alpha: TD learning rate.
        
    Returns:
        A tuple (Q, stats).
        Q is a numpy array Q[s,a] -> state-action value.
        stats is a list of tuples giving the episode lengths and returns.
    """
    
    # Keeps track of useful statistics
    stats = []
    
    for i_episode in tqdm(range(num_episodes)):
        i = 0
        R = 0

        # reset enviorment/get inital state and action
        state = env.reset()
        done = False 

        # run episode 
        while not done: 

            # select action and take step in env
            action = policy.sample_action(state)
            next_state, reward, done, _ = env.step(action)

            # update statistics 
            i+= 1
            R += reward 

            # TD update rule for off policy
            Q[state, action] +=  alpha * (reward + discount_factor * np.max(Q[next_state]) - Q[state, action])

            # state-action assignment
            state = next_state
        
        stats.append((i, R))
        
    episode_lengths, episode_returns = zip(*stats)
    return Q, (episode_lengths, episode_returns)
