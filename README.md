# AgentOps SDK

> AI 에이전트 관측성(Observability) + 트레이싱 + 평가 Python SDK

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.5.1-orange.svg)]()
[![Tests](https://img.shields.io/badge/tests-356%20passed-brightgreen.svg)]()

---

## TL;DR

```python
from agent_ops_sdk import AgentOpsClient, agent, tool

client = AgentOpsClient(
    db_url="postgresql://localhost/agentops",
    auto_instrument=True,   # OpenAI, Anthropic 등 9개 LLM 자동 추적
    user_id="user-001",     # 모든 span에 자동 전파
    tenant_id="acme",
)

@agent
def my_agent(query: str) -> str:
    docs = search(query)
    return call_llm(docs, query)

@tool
def search(query: str) -> list[str]:
    return ["결과1", "결과2"]

answer = my_agent("오늘 날씨 어때?")
client.shutdown()
```

**이것만으로** 함수 실행, LLM 토큰, 에러, 사용자 ID가 전부 PostgreSQL에 저장됩니다.

---

## 설치

```bash
pip install agent-ops-sdk
```

코어 의존성 3개: `opentelemetry-api`, `opentelemetry-sdk`, `psycopg`

```bash
# 선택
pip install agent-ops-sdk[langchain]  # LangChain 통합
pip install agent-ops-sdk[otlp]       # Jaeger, Grafana Tempo OTLP 내보내기
```

---

## 빠른 시작

### Step 1. DB 준비

```bash
createdb agentops
# SDK가 첫 연결 시 spans, scores 테이블을 자동 생성합니다
```

### Step 2. 클라이언트 초기화

```python
from agent_ops_sdk import AgentOpsClient

client = AgentOpsClient(
    db_url="postgresql://user:pass@localhost/agentops",
    auto_instrument=True,
)
```

### Step 3. 데코레이터 붙이기

```python
from agent_ops_sdk import agent, tool, generation

@tool
def search(query: str) -> list[str]:
    return ["문서1", "문서2"]

@generation
def call_llm(prompt: str) -> str:
    from openai import OpenAI
    resp = OpenAI().chat.completions.create(
        model="gpt-4o", messages=[{"role": "user", "content": prompt}]
    )
    return resp  # model, tokens, provider 자동 추출

@agent
def qa_agent(query: str) -> str:
    docs = search(query)
    return call_llm(f"문서: {docs}\n질문: {query}")
```

### Step 4. 실행

```python
result = qa_agent("AgentOps SDK란?")
client.shutdown()
```

DB에 저장되는 span 트리:
```
qa_agent     (agent)      - input, output
  search     (tool)       - tool_input, tool_output
  call_llm   (generation) - model, tokens, provider, finish_reason
```

---

## 핵심 기능

### 1. 데코레이터 7종

| 데코레이터 | 용도 | OTel operation |
|-----------|------|---------------|
| `@agent` | 에이전트 함수 | `invoke_agent` |
| `@tool` | 도구/API 호출 | `execute_tool` |
| `@generation` | LLM 호출 | `chat` |
| `@task` | 작업 단위 | `execute_task` |
| `@workflow` | 워크플로우 | `execute_workflow` |
| `@guardrail` | 안전장치 | `execute_guardrail` |
| `@retriever` | RAG 검색 | - |

모두 `@instrument(as_type="...")` 의 축약형입니다.

```python
# 동일한 코드
@agent
def my_func(): ...

@instrument(as_type="agent")
def my_func(): ...
```

### 2. 자동 계측 (코드 변경 0줄)

`auto_instrument=True` 한 줄이면 LLM SDK와 에이전트 프레임워크를 자동 추적합니다.

**LLM 프로바이더 (9개)**

| 프로바이더 | 패치 대상 |
|-----------|----------|
| OpenAI | `Completions.create` (sync/async) |
| Anthropic | `Messages.create` (sync/async) |
| Google GenAI | `Models.generate_content` (sync/async) |
| Cohere | `ClientV2.chat`, `chat_stream` |
| Mistral AI | `Chat.complete`, `Chat.stream` (sync/async) |
| LiteLLM | `completion`, `acompletion` |
| Groq | `Completions.create` (sync/async) |
| Together AI | `Completions.create` (sync/async) |
| IBM Watsonx | `ModelInference.generate/chat` (sync/async/stream) |

**에이전트 프레임워크 (11개)**

| 프레임워크 | 패치 대상 |
|-----------|----------|
| LangGraph | `CompiledGraph.invoke/ainvoke/stream/astream` |
| CrewAI | `Crew.kickoff/kickoff_async` |
| AutoGen | `AgentChat.run/run_stream` |
| OpenAI Agents | `Runner.run/run_sync/run_streamed` |
| Google ADK | `Runner.run_async` |
| MS Agent Framework | `ChatAgent.run` |
| LangChain | `AgentExecutor.invoke/ainvoke/stream/astream` |
| LlamaIndex | `BaseQueryEngine.query`, `BaseChatEngine.chat` + async |
| Haystack | `Pipeline.run/run_async` |
| Agno | `Agent.run/arun` |
| Smolagents | `MultiStepAgent.run` |

```python
# 특정 프로바이더/프레임워크만 선택
client = AgentOpsClient(
    db_url="...",
    auto_instrument=True,
    instrument_providers=["openai", "anthropic"],
    instrument_frameworks=True,
    instrument_framework_list=["langgraph", "crewai"],
)
```

### 3. 사용자 컨텍스트 전파

**방법 A: 클라이언트 레벨 (전체 적용)**

```python
client = AgentOpsClient(
    db_url="...",
    user_id="user-001",
    session_id="sess-abc",
    tenant_id="acme",
    metadata={"env": "prod"},
    tags=["v2", "production"],
)
# 이후 모든 span에 위 값들이 자동 전파
```

**방법 B: 블록 레벨 (요청별 오버라이드)**

```python
from agent_ops_sdk import trace_context

# 클라이언트 기본값 위에 요청별로 덮어쓰기
with trace_context(user_id="user-002", request_id="req-xyz"):
    result = my_agent("질문")
```

전파되는 속성:

| 파라미터 | span attribute | 설명 |
|----------|---------------|------|
| `user_id` | `agentops.user_id` | 사용자 식별자 |
| `session_id` | `agentops.session_id` | 세션 식별자 |
| `tenant_id` | `agentops.tenant_id` | 테넌트/조직 |
| `request_id` | `agentops.request_id` | 단일 요청 ID |
| `workflow_id` | `agentops.workflow_id` | 워크플로우 ID |
| `metadata` | `agentops.metadata` | JSON 메타데이터 |
| `tags` | `agentops.tags` | JSON 태그 배열 |

### 4. LLM 세부 정보 수동 기록

자동 추출이 안 되는 경우 수동으로 기록합니다.

```python
from agent_ops_sdk import update_current_observation

@generation
def call_custom_llm(prompt: str) -> str:
    result = my_api(prompt)
    update_current_observation(
        model="my-model",
        provider="custom",
        usage_input_tokens=150,
        usage_output_tokens=80,
        temperature=0.7,
        cost=0.003,
    )
    return result
```

### 5. 평가 지표 (76개 빌트인)

```python
# 숫자 점수
client.score("accuracy", 0.95, trace_id=trace_id)

# 불리언
client.score("tcr", True, trace_id=trace_id)

# 카테고리
client.score("workflow_execution", "success", trace_id=trace_id)

# 배치
client.score_batch([
    {"name": "accuracy", "value": 0.95},
    {"name": "csat", "value": 4.5},
], trace_id=trace_id)
```

Semi-auto 지표 (TraceStats 기반):

```python
from agent_ops_sdk import TraceStats

stats = TraceStats(
    total_tool_calls=10, successful_tool_calls=9,
    retried_tool_calls=1, total_spans=5,
    error_spans=0, workflow_errors=0,
)
results = client.submit_all_auto_metrics(stats, trace_id=trace_id)
# {"tool_efficiency": 0.9, "retry_rate": 0.1, "error_rate": 0.0, ...}
```

<details>
<summary>76개 빌트인 지표 카테고리 보기</summary>

| 카테고리 | 개수 | 예시 |
|----------|------|------|
| Native (기본 성능) | 8 | `tcr`, `accuracy`, `hallucination_rate`, `latency_ms` |
| Agentic (에이전트 행동) | 3 | `tool_selection_accuracy`, `workflow_execution` |
| DeepEval (LLM-as-Judge) | 5 | `g_eval`, `toxicity`, `bias`, `answer_relevancy` |
| RAGAS (RAG 품질) | 7 | `ragas_faithfulness`, `ragas_groundedness` |
| User Effectiveness | 4 | `user_tcr`, `error_rate`, `critical_failure_rate` |
| User Efficiency | 3 | `turns_to_completion`, `first_turn_success_rate` |
| User Satisfaction | 7 | `csat`, `nps`, `sentiment_score`, `early_exit_rate` |
| Foundry General | 6 | `coherence`, `fluency`, `relevance`, `f1_score` |
| Foundry Text Similarity | 5 | `bleu_score`, `rouge_score`, `meteor_score` |
| Foundry RAG | 13 | `retrieval`, `gpt_groundedness`, `response_completeness` |
| Foundry Risk & Safety | 8 | `hate_unfairness`, `violence`, `code_vulnerability` |
| Foundry Agent | 8 | `intent_resolution`, `tool_call_accuracy`, `task_adherence` |

</details>

### 6. 검증 도구

```python
from agent_ops_sdk import validate_trace_spans

result = validate_trace_spans(exporter.get_finished_spans())
assert result.valid  # orphan span, time inversion, 필수 속성 누락 검사
```

---

## 프레임워크 예시

### LangGraph (루프 + 조건부 라우팅)

```python
from langgraph.graph import StateGraph, START, END
from agent_ops_sdk import instrument

@instrument(as_type="agent", name="researcher")
def research_node(state): ...

@instrument(as_type="agent", name="writer")
def write_node(state): ...

@instrument(as_type="agent", name="supervisor")
def run_workflow(query: str) -> dict:
    graph = StateGraph(State)
    graph.add_node("research", research_node)
    graph.add_node("writer", write_node)
    graph.add_edge(START, "research")
    graph.add_edge("research", "writer")
    app = graph.compile()
    return app.invoke({"query": query})
```

### CrewAI

```python
@instrument(as_type="agent", name="crew-pipeline")
def run_crew(topic: str) -> str:
    research = crew_researcher(topic)
    analysis = crew_analyst(research)
    return crew_writer(analysis, topic)
```

### AutoGen

```python
@instrument(as_type="agent", name="autogen-team")
def run_team(query: str) -> str:
    draft = researcher(query)
    review = critic(draft)
    if not review["approved"]:
        draft = refiner(draft, review["review"])
    return draft
```

---

## DB 스키마

SDK가 자동 생성하는 2개 테이블:

### spans

| 컬럼 | 타입 | 설명 |
|------|------|------|
| `trace_id` | TEXT PK | 32자 hex |
| `span_id` | TEXT PK | 16자 hex |
| `parent_span_id` | TEXT | 부모 span |
| `name` | TEXT | 함수명 |
| `status_code` | TEXT | UNSET / OK / ERROR |
| `attributes` | JSONB | 모든 속성 |

### scores

| 컬럼 | 타입 | 설명 |
|------|------|------|
| `id` | TEXT PK | UUID |
| `trace_id` | TEXT | Trace ID |
| `name` | TEXT | 지표명 |
| `value` | DOUBLE | 수치 값 |

### SQL 예시

```sql
-- 최근 에이전트 실행
SELECT trace_id, name, status_code,
       (end_time_unix_nano - start_time_unix_nano) / 1000000 AS latency_ms,
       attributes->>'agentops.user_id' AS user_id
FROM spans
WHERE parent_span_id IS NULL
ORDER BY created_at DESC LIMIT 20;

-- LLM 토큰 사용량
SELECT attributes->>'gen_ai.request.model' AS model,
       COUNT(*) AS calls,
       SUM((attributes->>'gen_ai.usage.input_tokens')::int) AS input_tokens,
       SUM((attributes->>'gen_ai.usage.output_tokens')::int) AS output_tokens
FROM spans
WHERE attributes->>'agentops.observation_type' = 'generation'
GROUP BY model;

-- 테넌트별 에러율
SELECT attributes->>'agentops.tenant_id' AS tenant,
       COUNT(*) AS total,
       COUNT(*) FILTER (WHERE status_code = 'ERROR') AS errors
FROM spans
WHERE attributes->>'agentops.observation_type' = 'agent'
GROUP BY tenant;
```

---

## 설정

### 환경 변수

| 변수 | 설명 | 기본값 |
|------|------|--------|
| `AGENTOPS_DB_URL` | PostgreSQL URL | `""` (비활성) |
| `AGENTOPS_ENABLED` | 활성화 여부 | `"true"` |
| `AGENTOPS_DEBUG` | 디버그 로깅 | `"false"` |
| `OTEL_SERVICE_NAME` | 서비스명 | `"agent-ops-sdk"` |

### 클라이언트 전체 옵션

```python
client = AgentOpsClient(
    # 필수
    db_url="postgresql://user:pass@localhost/agentops",

    # 기본 설정
    service_name="my-service",
    enabled=True,

    # 자동 계측
    auto_instrument=True,                          # LLM + Framework 모두
    instrument_providers=["openai", "anthropic"],   # 특정 LLM만
    instrument_frameworks=True,                     # Framework만 별도 제어
    instrument_framework_list=["langgraph"],         # 특정 Framework만

    # 사용자 컨텍스트 (모든 span에 자동 전파)
    user_id="user-001",
    session_id="sess-abc",
    tenant_id="acme",
    request_id="req-123",
    workflow_id="wf-research",
    metadata={"env": "prod", "version": "2.0"},
    tags=["production", "v2"],
)
```

---

## 공개 API (35개)

```python
from agent_ops_sdk import (
    # 메인
    AgentOpsClient, AgentOpsConfig,
    # 데코레이터
    instrument, agent, tool, task, workflow, guardrail, generation, retriever,
    # 컨텍스트
    trace_context, update_current_observation, set_observation_io,
    get_current_trace_id, get_current_observation_id,
    # 자동 계측
    patch_all, unpatch_all, patch_frameworks, unpatch_frameworks,
    # 지표
    TraceStats, MetricDefinition, ScoreInput,
    get_metric, all_metrics, metrics_by_category, register_custom_metric,
    # 타입
    ObservationType, ScoreDataType, CollectionMode, MetricCategory,
    # 검증
    validate_trace_spans, ValidationResult, ValidationIssue,
)
```

---

## 설계 원칙

| 원칙 | 설명 |
|------|------|
| **Non-Breaking** | SDK 오류가 사용자 앱을 절대 중단시키지 않음 |
| **Zero Config** | DB URL 한 줄이면 시작 |
| **OTel 표준** | GenAI Semantic Conventions 준수 |
| **Async-First** | BatchSpanProcessor로 지연 최소화 |
| **Graceful Degradation** | DB 없어도 에이전트 코드 정상 동작 |

---

## 개발

```bash
git clone <repo-url> && cd agent-ops-sdk
uv sync
uv run pytest tests/ -v    # 356 passed, 2 skipped
uv build                   # dist/agent_ops_sdk-0.5.1-py3-none-any.whl
```

---

## 라이선스

MIT License
