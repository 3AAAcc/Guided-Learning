from __future__ import annotations

import argparse
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from learning_web.model_clients import LocalQwenLearningModels, MockLearningModels
from learning_web.planner_clients import MockPlannerClient, TextGeneratorPlannerClient
from learning_web.service import LearningDemoService


STATIC_DIR = Path(__file__).resolve().parent / "static"


class StartRequest(BaseModel):
    user_input: str


class AnswerRequest(BaseModel):
    answer: str


def _bad_request(exc: ValueError) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


def create_app(service: LearningDemoService) -> FastAPI:
    app = FastAPI(title="Personalized Learning Demo")
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        index_path = STATIC_DIR / "index.html"
        if index_path.exists():
            return FileResponse(index_path)
        return HTMLResponse("<!doctype html><html><body><h1>Personalized Learning Demo</h1></body></html>")

    @app.get("/api/health")
    def health():
        return service.health()

    @app.post("/api/start")
    def start(request: StartRequest):
        try:
            return service.start(request.user_input)
        except ValueError as exc:
            raise _bad_request(exc) from exc

    @app.post("/api/answer")
    def answer(request: AnswerRequest):
        try:
            return service.answer(request.answer)
        except ValueError as exc:
            raise _bad_request(exc) from exc

    @app.post("/api/finalize")
    def finalize():
        try:
            return service.finalize()
        except ValueError as exc:
            raise _bad_request(exc) from exc

    @app.post("/api/reset")
    def reset():
        return service.reset()

    return app


def build_service(args: argparse.Namespace) -> LearningDemoService:
    if args.mock:
        models = MockLearningModels()
    else:
        models = LocalQwenLearningModels.from_pretrained(
            question_model_path=args.question_model_path,
            answer_model_path=args.answer_model_path,
            question_device_map=args.question_device_map,
            answer_device_map=args.answer_device_map,
            torch_dtype=args.torch_dtype,
        )
    planner = None
    if args.mock_planner:
        planner = MockPlannerClient()
    elif args.planner_use_answer_model:
        generator = getattr(models, "answer_generator", None)
        if generator is None or not hasattr(generator, "generate_text"):
            raise ValueError("--planner-use-answer-model requires LocalQwenLearningModels")
        planner = TextGeneratorPlannerClient(generator.generate_text)
    return LearningDemoService(models=models, min_turns=args.min_turns, max_turns=args.max_turns, planner=planner)


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve the personalized learning web demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--mock", action="store_true", help="Use mock model clients for CPU smoke tests")
    parser.add_argument("--question-model-path", default="checkpoints/best_proactive_questioner")
    parser.add_argument("--answer-model-path", default="models/Qwen3.6-35B-A3B")
    parser.add_argument("--question-device-map", default="auto")
    parser.add_argument("--answer-device-map", default="auto")
    parser.add_argument("--torch-dtype", default="auto")
    parser.add_argument("--min-turns", type=int, default=1)
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--mock-planner", action="store_true", help="Use a deterministic mock planner")
    parser.add_argument("--planner-use-answer-model", action="store_true", help="Reuse the local answer model as the planner inside the backend process")
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(create_app(build_service(args)), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
