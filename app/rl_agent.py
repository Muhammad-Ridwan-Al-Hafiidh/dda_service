import numpy as np
from .models import DDAInput
from typing import Dict

class RLAgent:
    """
    Agen Q-learning untuk Dynamic Difficulty Adjustment dengan Topic Level Integration.
    State = (accuracy_bucket, topic_level)
    Actions = ['easy', 'medium', 'hard']
    """
    def __init__(self, learning_rate=0.1, discount_factor=0.9, exploration_rate=0.1):
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = exploration_rate
        # Q-table dimensi: [accuracy_state (0-3)] x [topic_level (0-4)] x [difficulty_action (0-2)]
        self.q_table = np.zeros((4, 5, 3))
        self.actions = ['easy', 'medium', 'hard']

    def _get_accuracy_state(self, dda_input: DDAInput) -> int:
        """Hitung state berdasarkan akurasi (0-3)"""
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

    def _get_topic_level_state(self, dda_input: DDAInput, topic: str = None) -> int:
        """Hitung topic level state (0-4)"""
        if not dda_input.topic_levels:
            return 0
        
        # Jika topic diberikan, gunakan level untuk topic tersebut
        if topic and topic in dda_input.topic_levels:
            level = min(dda_input.topic_levels[topic], 4)  # Cap at 4
            return max(0, level)
        
        # Jika tidak, gunakan rata-rata topic level
        levels = list(dda_input.topic_levels.values())
        if levels:
            avg_level = int(np.mean(levels))
            return min(max(0, avg_level), 4)
        return 0

    def _get_combined_state(self, dda_input: DDAInput, topic: str = None) -> tuple:
        """Return (accuracy_state, topic_level_state)"""
        accuracy_state = self._get_accuracy_state(dda_input)
        topic_level_state = self._get_topic_level_state(dda_input, topic)
        return (accuracy_state, topic_level_state)

    def choose_action(self, dda_input: DDAInput, topic: str = None) -> str:
        """Pilih difficulty berdasarkan accuracy dan topic level"""
        accuracy_state, topic_level_state = self._get_combined_state(dda_input, topic)
        
        if np.random.uniform(0, 1) < self.epsilon:
            action_index = np.random.choice(len(self.actions))
        else:
            action_index = int(np.argmax(
                self.q_table[accuracy_state, topic_level_state, :]
            ))
        
        return self.actions[action_index]

    def update_q_table(self, dda_input: DDAInput, topic: str = None):
        """Update Q-table berdasarkan hasil terakhir"""
        if not dda_input.session_logs:
            return
        
        last_log = dda_input.session_logs[-1]
        
        # Reward: correct answer = +1, incorrect = -1
        # Tambahan bonus jika topic level meningkat
        reward = 1 if last_log.is_correct else -1
        
        # Bonus untuk progres topic (jika ada peningkatan level)
        if dda_input.topic_levels and last_log.topic in dda_input.topic_levels:
            topic_level = dda_input.topic_levels[last_log.topic]
            if topic_level > 0:
                reward += 0.2 * (topic_level - 1)  # Bonus kecil untuk level tinggi
        
        # State sebelumnya (tanpa last log)
        prev_logs = dda_input.session_logs[:-1]
        prev_input = DDAInput(
            user_id=dda_input.user_id, 
            session_logs=prev_logs,
            topic_levels=dda_input.topic_levels
        )
        
        prev_accuracy_state, prev_topic_state = self._get_combined_state(prev_input, last_log.topic)
        curr_accuracy_state, curr_topic_state = self._get_combined_state(dda_input, last_log.topic)
        
        # Get action index
        try:
            action_index = self.actions.index(last_log.difficulty)
        except ValueError:
            return
        
        # Q-learning update
        old_value = self.q_table[prev_accuracy_state, prev_topic_state, action_index]
        next_max = float(np.max(
            self.q_table[curr_accuracy_state, curr_topic_state, :]
        ))
        new_value = (
            (1 - self.lr) * old_value + 
            self.lr * (reward + self.gamma * next_max)
        )
        self.q_table[prev_accuracy_state, prev_topic_state, action_index] = new_value

    def get_topic_recommendation(self, dda_input: DDAInput, current_topic: str = None) -> tuple:
        """Return (difficulty, topic_level_insight)"""
        difficulty = self.choose_action(dda_input, current_topic)
        
        # Insight tentang topic level saat ini
        topic_level_state = self._get_topic_level_state(dda_input, current_topic)
        
        return (difficulty, topic_level_state)


# Single global agent instance
agent = RLAgent()
