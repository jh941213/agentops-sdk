# Git 변경 이력

## 브랜치
- 작업 브랜치: `feature/agentops-fix-2-5`
- 기준 브랜치: `main`

## 2026-02-23 업데이트
1. `9864283` `[chore] 작업 기준점 및 git 작업 가이드 추가`
- `git.md` 추가
- 작업 단위 커밋/롤백 규칙 문서화

2. `fbb440e` `[feat] 공개 API 호환 계층 추가`
- `src/agent_ops_sdk/compat.py` 추가
- `init/get_client/start_trace/end_trace/TraceContext` 추가
- `src/agent_ops_sdk/__init__.py` export 연결
- `tests/test_compat_api.py` 추가

3. `0885620` `[feat] 자동계측 확장과 콜백 통합 추가`
- OpenAI 계측 확장: completions/embeddings/images/responses/assistants/runs
- import-hook 자동계측 + 버전 게이팅 추가
- LangChain/DSPy callback 통합 계층 추가
- 관련 테스트 추가:
  - `tests/test_auto_instrument_openai_coverage.py`
  - `tests/test_auto_instrument_import_hook.py`
  - `tests/test_callbacks.py`

## 검증 이력
- 정적 검사: `ruff check` 통과
- 테스트: 9 passed

## 롤백 참고
- 특정 커밋 되돌리기: `git revert <commit_hash>`
- 특정 파일만 복원: `git checkout <commit_hash> -- <file>`
