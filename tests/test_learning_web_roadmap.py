import unittest

from learning_web.roadmap import build_causal_roadmap, build_learning_graph, build_visual_learning_view, fallback_extract_roadmap, normalize_roadmap, parse_roadmap_json


class LearningWebRoadmapTest(unittest.TestCase):
    def test_parse_roadmap_json_accepts_fenced_json(self):
        fence = "`" * 3
        payload = '{"roadmap":[{"stage":"阶段 1","title":"建立直觉","duration":"第1周","user_state":["已有基础: 零基础"],"tasks":["看案例"],"rationale":["零基础"],"checkpoints":["能说清任务"],"next_condition":"能说清任务后进入练习"}]}'
        parsed = parse_roadmap_json(f"{fence}json\n{payload}\n{fence}")

        self.assertEqual(parsed[0]["title"], "建立直觉")
        self.assertEqual(parsed[0]["tasks"], ["看案例"])
        self.assertEqual(parsed[0]["rationale"], ["零基础"])
        self.assertEqual(parsed[0]["user_state"], ["已有基础: 零基础"])
        self.assertEqual(parsed[0]["next_condition"], "能说清任务后进入练习")

    def test_fallback_extract_roadmap_from_markdown_headings(self):
        markdown = "# 个性化学习方案\n## 阶段 1：建立 CV 直觉\n- 看两个案例\n## 阶段 2：Python 图像基础\n- 完成小练习"

        roadmap = fallback_extract_roadmap(markdown)

        self.assertEqual([item["title"] for item in roadmap], ["建立 CV 直觉", "Python 图像基础"])
        self.assertEqual(roadmap[0]["stage"], "阶段 1")


    def test_build_causal_roadmap_links_profile_state_tasks_and_next_condition(self):
        markdown = """# 个性化学习方案
## 阶段 1：基础激活
- 每天听 15 分钟英文输入
- 检查点：能完成 1 分钟自我介绍
## 阶段 2：场景交流
- 围绕日常话题做问答练习
"""
        profile_summary = [
            {"label": "学习目标", "status": "collected", "value": "想学英语"},
            {"label": "已有基础", "status": "collected", "value": "高中学过"},
            {"label": "可投入时间", "status": "collected", "value": "每天一小时"},
            {"label": "输出偏好", "status": "missing", "value": "待补充"},
        ]

        roadmap = build_causal_roadmap(markdown, profile_summary)

        self.assertEqual(len(roadmap), 2)
        self.assertIn("每天听 15 分钟英文输入", roadmap[0]["tasks"])
        self.assertIn("能完成 1 分钟自我介绍", roadmap[0]["checkpoints"][0])
        self.assertIn("学习目标: 想学英语", roadmap[0]["user_state"])
        self.assertIn("已有基础: 高中学过", roadmap[0]["user_state"])
        self.assertIn("能完成 1 分钟自我介绍", roadmap[0]["next_condition"])


    def test_build_learning_graph_creates_profile_task_knowledge_and_feedback_nodes(self):
        roadmap = [
            {
                "stage": "阶段 1",
                "title": "比赛交流入门",
                "tasks": ["每天练习 20 分钟战队语音句型"],
                "rationale": ["基于学习目标安排口语场景"],
                "checkpoints": ["能完成 3 分钟战术沟通"],
                "next_condition": "能完成 3 分钟战术沟通后进入下一阶段",
            }
        ]
        profile_summary = [
            {"label": "已有基础", "status": "confirmed", "value": "已有英语基础"},
            {"label": "学习目标", "status": "confirmed", "value": "加入俄罗斯战队并与队员交流"},
            {"label": "学习偏好", "status": "missing", "value": ""},
            {"label": "不再追问", "status": "do_not_ask", "value": "学习方向/成果/能力等级"},
        ]

        graph = build_learning_graph(roadmap, profile_summary)
        nodes = graph["nodes"]
        edges = graph["edges"]
        by_type = {}
        for node in nodes:
            by_type.setdefault(node["type"], []).append(node)

        self.assertTrue(any(node["label"] == "用户画像" for node in by_type["user"]))
        self.assertTrue(any(node["label"] == "已有基础" and "已有英语基础" in node["detail"] for node in by_type["profile"]))
        self.assertTrue(any(node["label"] == "比赛交流入门" for node in by_type["task"]))
        self.assertTrue(any("战队语音句型" in node["label"] for node in by_type["knowledge"]))
        self.assertTrue(any("3 分钟战术沟通" in node["label"] for node in by_type["checkpoint"]))
        self.assertTrue(any(node["type"] == "feedback" for node in nodes))
        self.assertTrue(any(edge["label"] == "画像约束" for edge in edges))
        self.assertTrue(any(edge["label"] == "对应练习" for edge in edges))
        self.assertTrue(any(edge["label"] == "反馈更新" for edge in edges))


    def test_build_visual_learning_view_compresses_raw_graph_for_display(self):
        roadmap = [
            {
                "stage": "阶段 1",
                "title": "学习目标和适用对象判断",
                "duration": "每天几十分钟",
                "tasks": ["每天学习 10 个俄语电竞场景词汇", "每周和语伴做一次 15 分钟对话"],
                "checkpoints": ["能与队员完成基础问候和战术沟通"],
                "next_condition": "完成一周自测后调整下一轮任务",
            },
            {
                "stage": "阶段 2",
                "title": "阶段安排",
                "duration": "3个月",
                "tasks": ["练习常用问候句", "复盘语音交流卡顿点"],
                "checkpoints": ["每周完成一次口语自测"],
                "next_condition": "根据口语自测调整",
            },
        ]
        profile_summary = [
            {"label": "已有基础", "status": "confirmed", "value": "已有英语基础"},
            {"label": "学习目标", "status": "confirmed", "value": "加入俄罗斯战队并与队员交流"},
            {"label": "学习者背景/身份", "status": "confirmed", "value": "电竞选手"},
            {"label": "可投入时间", "status": "confirmed", "value": "每天几十分钟"},
            {"label": "学习偏好", "status": "confirmed", "value": "自学加语音交流"},
            {"label": "学习阶段", "status": "inferred", "value": "需要入门探索"},
            {"label": "不再追问", "status": "do_not_ask", "value": "专业方向或具体项目成果"},
        ]

        view = build_visual_learning_view(roadmap, profile_summary)

        self.assertEqual(view["type"], "semantic_learning_route")
        self.assertLessEqual(len(view["profile"]["fields"]), 6)
        self.assertEqual(view["user"]["title"], "用户A")
        self.assertIn("俄罗斯战队", view["learning_goal"]["title"])
        self.assertLessEqual(len(view["recommended_tasks"]), 2)
        self.assertLessEqual(len(view["prerequisite_chain"]), 4)
        self.assertLessEqual(len(view["related_knowledge"]), 3)
        self.assertIn("feedback", view)
        self.assertIn("weakness", view)
        self.assertTrue(any(edge["label"] == "反馈更新" for edge in view["edges"]))

    def test_normalize_roadmap_limits_empty_fields(self):
        roadmap = normalize_roadmap([{"title": "入门", "tasks": "看案例", "rationale": ["零基础"]}])

        self.assertEqual(roadmap[0]["stage"], "阶段 1")
        self.assertEqual(roadmap[0]["tasks"], ["看案例"])
        self.assertEqual(roadmap[0]["checkpoints"], [])
        self.assertEqual(roadmap[0]["user_state"], [])
        self.assertEqual(roadmap[0]["next_condition"], "")


if __name__ == "__main__":
    unittest.main()
