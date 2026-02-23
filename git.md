# Git 작업 관리 규칙

## 브랜치 전략
- 메인 브랜치: `main`
- 기능 작업 브랜치: `feature/*`

## 커밋 원칙
- 작업 단위별로 즉시 커밋
- 커밋 메시지 형식: `[타입] 제목`
- 타입: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`

## 권장 작업 순서
1. 변경 전 상태 확인
   - `git status`
   - `git diff --stat`
2. 기능 단위 수정
3. 단위 검증(테스트/린트)
4. 즉시 커밋

## 롤백 방법
- 특정 커밋으로 임시 복원:
  - `git checkout <commit_hash> -- <file>`
- 기능 브랜치에서 이전 커밋으로 되돌리기:
  - `git revert <commit_hash>`
- 작업 시작 기준점으로 이동:
  - `git reset --hard <baseline_commit_hash>`

## 이번 작업 범위
- 항목 2: 공개 API 호환 계층(`init/start_trace/end_trace`) 추가
- 항목 3: OpenAI 계측 범위 확장
- 항목 4: import-hook 기반 자동 계측 + 버전 게이팅 추가
- 항목 5: Callback 통합 계층 추가
