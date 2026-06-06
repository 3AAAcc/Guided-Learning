import unittest

from learning_web.dialogue_state import DialogueState, DialogueTurn


class LearningWebDialogueStateTest(unittest.TestCase):
    def test_new_state_starts_empty(self):
        state = DialogueState(user_input="我想学 Python")

        self.assertEqual(state.session_id, "default")
        self.assertEqual(state.user_input, "我想学 Python")
        self.assertEqual(state.history, [])
        self.assertEqual(state.turn_count, 0)
        self.assertEqual(state.status, "idle")
        self.assertIsNone(state.final_answer)

    def test_add_question_and_answer_updates_history(self):
        state = DialogueState(user_input="我想学 Python")

        state.add_question("你现在有什么编程基础？")
        state.add_answer("学过一点 C。")

        self.assertEqual(state.turn_count, 1)
        self.assertEqual(
            state.history,
            [DialogueTurn(question="你现在有什么编程基础？", answer="学过一点 C。")],
        )
        self.assertEqual(state.status, "asking")

    def test_add_answer_requires_pending_question(self):
        state = DialogueState(user_input="我想学 Python")

        with self.assertRaisesRegex(ValueError, "no pending question"):
            state.add_answer("学过一点 C。")

    def test_add_question_rejects_unresolved_pending_question(self):
        state = DialogueState(user_input="我想学 Python")

        state.add_question("你现在有什么基础？")

        with self.assertRaisesRegex(ValueError, "pending question"):
            state.add_question("你每天能学多久？")

    def test_mark_ready_requires_answered_pending_question(self):
        state = DialogueState(user_input="我想学 Python")

        state.add_question("你现在有什么基础？")

        with self.assertRaisesRegex(ValueError, "pending question"):
            state.mark_ready({"ready": True})

    def test_to_public_dict_serializes_final_state(self):
        state = DialogueState(user_input="我想学 Python")
        state.add_question("你现在有什么基础？")
        state.add_answer("零基础。")
        state.mark_final("最终方案")

        public = state.to_public_dict()

        self.assertEqual(public["status"], "final")
        self.assertEqual(public["final_answer"], "最终方案")
        self.assertEqual(public["turn_count"], 1)
        self.assertEqual(public["history"][0]["question"], "你现在有什么基础？")


if __name__ == "__main__":
    unittest.main()
