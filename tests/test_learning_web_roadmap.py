import unittest

from learning_web.roadmap import fallback_extract_roadmap, normalize_roadmap, parse_roadmap_json


class LearningWebRoadmapTest(unittest.TestCase):
    def test_parse_roadmap_json_accepts_fenced_json(self):
        fence = "`" * 3
        payload = '{"roadmap":[{"stage":"阶段 1","title":"建立直觉","duration":"第1周","tasks":["看案例"],"rationale":["零基础"],"checkpoints":["能说清任务"]}]}'
        parsed = parse_roadmap_json(f"{fence}json\n{payload}\n{fence}")

        self.assertEqual(parsed[0]["title"], "建立直觉")
        self.assertEqual(parsed[0]["tasks"], ["看案例"])
        self.assertEqual(parsed[0]["rationale"], ["零基础"])

    def test_fallback_extract_roadmap_from_markdown_headings(self):
        markdown = "# 个性化学习方案\n## 阶段 1：建立 CV 直觉\n- 看两个案例\n## 阶段 2：Python 图像基础\n- 完成小练习"

        roadmap = fallback_extract_roadmap(markdown)

        self.assertEqual([item["title"] for item in roadmap], ["建立 CV 直觉", "Python 图像基础"])
        self.assertEqual(roadmap[0]["stage"], "阶段 1")

    def test_normalize_roadmap_limits_empty_fields(self):
        roadmap = normalize_roadmap([{"title": "入门", "tasks": "看案例", "rationale": ["零基础"]}])

        self.assertEqual(roadmap[0]["stage"], "阶段 1")
        self.assertEqual(roadmap[0]["tasks"], ["看案例"])
        self.assertEqual(roadmap[0]["checkpoints"], [])


if __name__ == "__main__":
    unittest.main()
