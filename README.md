# StudyBuddy

PDF 학습자료 기반 개인 맞춤형 자격증 학습 도우미 (캡스톤설계). 전부 로컬 PC에서 실행하고, 외부 통신은 Gemini API 호출뿐입니다.

## 현재 상태
- **선생님 구성**: 선생님을 만들면 '선생님 구성' 화면(① 이름 → ② 자료 넣기[PDF 업로드·파싱·청킹·저장] → ③ 대화 시작)으로 이어짐. 자료를 넣는 과정 = 선생님을 만드는 과정
- **선생님**: 이름 + 자료 묶음. 'SQLD 선생님', '정보처리기사 선생님'처럼 만들어 두고 클릭으로 바꿔 부를 수 있음. 앱을 껐다 켜도 유지(모델을 새로 만드는 게 아님 — 자료를 검색해서 근거로 쓰는 RAG 구조)
- **대화 세션**: 선생님마다 ChatGPT처럼 여러 대화를 만들고, 다른 대화를 하다 돌아와도 그 대화의 맥락이 이어짐(디스크에 저장)
- **근거 원문 보기**: 답변 아래 근거마다 '📄 원문 페이지 열기' → 해당 PDF 쪽을 원본 그대로 보여주고 근거 문장은 형광펜 표시(저장할 때 원본 사본을 `data/materials/`에 보관, 암호 PDF의 비밀번호는 같은 폴더 `.passwords.json`에 글자 그대로 기억 — 암호화 아님)
- **자료 열람**: 자료 관리의 각 자료 옆 '📖 열기' → 저장해 둔 원본 PDF를 쪽별로(이전/다음/쪽 번호 입력) 넘겨 봄
- 챗봇: Gemini 연동 + 스트리밍 + 대화 이력, 선생님의 자료만 근거로 답변하고 근거(파일명·페이지) 표시, 자료에 없으면 "찾지 못했어요"
- PDF 파싱·청킹 → 선택한 선생님에게 저장(로컬 임베딩 `Qwen3-Embedding-4B` + Chroma `data/chroma/`)
- 설계서: `docs/` (기술 결정 / 4번 임베딩·저장 / 8번 퀴즈)
- **학습 퀴즈**: 자료에서 객관식 문제를 만들고, 정답·출처는 코드가 관리하고 채점도 코드로 해서 같은 답은 항상 같은 결과가 나옴. 자료의 목차에서 뽑은 단원을 골라 출제할 수 있고, 틀린 문제는 다시 풀기·점수 기록 지원
- 설명 스타일(선생님마다 말투·분량 선택), 대화형 레슨, 대화 내보내기, 키워드+의미 검색 결합 구현

## 실행 방법 (맥 터미널, 프로젝트 폴더에서)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # .env 를 열어 GEMINI_API_KEY 를 입력
streamlit run app.py        # 브라우저에서 http://localhost:8501
```

## 임베딩 모델을 바꿨다면 (저장된 자료 다시 저장)

앱을 끈 뒤 프로젝트 폴더에서 `python -m studybuddy.reembed` — 백업 폴더(`data/chroma_backup_날짜`)를 만든 뒤, 저장된 청크 글자는 그대로 두고 벡터만 새 모델로 다시 만듭니다(원본 PDF 불필요).

## 테스트 (Gemini 호출 없이 가짜 클라이언트로 검증)
```bash
python -m pytest -q
```
처음 `pip install` 은 PyTorch 때문에 오래 걸리고, 임베딩 모델(약 0.5GB)은 처음 '지식베이스에 저장'을 누를 때 한 번 내려받습니다.

## 구조
```
app.py                  화면 (Streamlit) — 로직 없이 화면만
studybuddy/config.py    .env 설정 읽기
studybuddy/pdf_loader.py  PDF → 페이지별 텍스트
studybuddy/chunker.py   텍스트 → 청크 (알고리즘 설명은 파일 맨 위 주석)
studybuddy/llm.py       Gemini 호출 (스트리밍, 이력, 참고 자료 전달)
studybuddy/embedder.py  문장 → 벡터 (로컬 임베딩 모델)
studybuddy/knowledge_base.py  Chroma 저장·검색
studybuddy/rag.py       검색 결과 → LLM 참고 자료/근거 표시용 데이터, 후속 질문 검색어
studybuddy/teachers.py  선생님 만들기/목록/삭제 (선생님 = Chroma 컬렉션 하나)
studybuddy/sessions.py  대화 세션 저장·복원 (data/chats/)
studybuddy/materials.py PDF 원본 사본 보관 + 근거 쪽 그림/형광펜
studybuddy/quiz.py      학습 퀴즈 (문제 생성은 LLM, 정답·출처 관리와 채점은 코드)
studybuddy/outline.py   자료의 단원(목차) 뽑기 — 단원별 퀴즈의 바탕
studybuddy/lesson.py    대화형 레슨 (한 번에 한 개념 설명 → 확인 질문)
studybuddy/style.py     설명 스타일 선택
studybuddy/keyword.py   키워드(BM25)+의미 검색 결합
studybuddy/export.py    대화·레슨 마크다운 내보내기
samples/                연습용 샘플 PDF (직접 만든 짧은 DB 강의노트)
docs/                   설계·결정 문서
tests/                  테스트
```

## 주의
- `data/` 폴더에는 지식베이스·대화 기록과 **업로드한 PDF 원본 사본**이 들어갑니다. 폴더를 공유·제출할 때는 `data/` 도 빼세요.
- `.env` 에는 API 키가 들어갑니다. 폴더를 백업·압축해서 공유하거나 제출할 때는 `.env` 를 빼세요.
