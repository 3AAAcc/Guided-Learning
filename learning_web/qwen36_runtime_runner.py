from __future__ import annotations

from learning_web.qwen36_runtime import prepare_qwen36_text_runtime


def main() -> int:
    prepare_qwen36_text_runtime()
    from learning_web.app import main as app_main

    return app_main()


if __name__ == "__main__":
    raise SystemExit(main())
