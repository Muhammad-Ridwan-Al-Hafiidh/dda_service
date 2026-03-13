import numpy as np
from .models import DDAInput

class RLAgent:
    """
    Agen Q-learning sederhana untuk Dynamic Difficulty Adjustment.
    State didasarkan pada akurasi peserta (4 bucket).
    Actions = ['easy', 'medium', 'hard']
    """
    def __init__(self, learning_rate=0.1, discount_factor=0.9, exploration_rate=0.1):
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = exploration_rate
        self.q_table = np.zeros((4, 3))
        self.actions = ['easy', 'medium', 'hard']

    def _get_state(self, dda_input: DDAInput) -> int:
        if not dda_input.session_logs:
            return 0
        correct_answers = sum(1 for log in dda_input.session_logs if log.is_correct)
        total_answers = len(dda_input.session_logs)
        accuracy = correct_answers / total_answers if total_answers > 0 else 0
        if accuracy <= 0.25:
            return 0
        elif accuracy <= 0.50:
            return 1
        elif accuracy <= 0.75:
            return 2
        else:
            return 3

    def choose_action(self, dda_input: DDAInput) -> str:
        state = self._get_state(dda_input)
        if np.random.uniform(0, 1) < self.epsilon:
            action_index = np.random.choice(len(self.actions))
        else:
            action_index = int(np.argmax(self.q_table[state, :]))
        return self.actions[action_index]

    def update_q_table(self, dda_input: DDAInput):
        if not dda_input.session_logs:
            return
        last_log = dda_input.session_logs[-1]
        reward = 1 if last_log.is_correct else -1
        prev_logs = dda_input.session_logs[:-1]
        prev_input = DDAInput(user_id=dda_input.user_id, session_logs=prev_logs)
        state = self._get_state(prev_input)
        next_state = self._get_state(dda_input)
        try:
            action_index = self.actions.index(last_log.difficulty)
        except ValueError:
            return
        old_value = self.q_table[state, action_index]
        next_max = float(np.max(self.q_table[next_state, :]))
        new_value = (1 - self.lr) * old_value + self.lr * (reward + self.gamma * next_max)
        self.q_table[state, action_index] = new_value

# Single global agent instance
agent = RLAgent()
