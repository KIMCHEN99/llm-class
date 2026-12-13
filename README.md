# LLM 수업 코드 분석

대규모 언어 모델 입문 수업에서 실습한 코드를 직접 실행하고 수업에서 배운 이론과 한 줄씩 비교한 저장소입니다. 노트북 두 개에는 코드와 실행 결과와 내가 이해한 내용이 함께 들어 있고 마지막으로 수업 내용을 적용해 만든 Conan Lens 앱을 바로 써 볼 수 있습니다.

## 노트북

| 노트북 | 내용 | 열기 |
| --- | --- | --- |
| [01_rnn_lstm.ipynb](01_rnn_lstm.ipynb) | RNN과 LSTM의 수식을 코드와 비교하고 기울기 소실과 Attention까지 정리 | <a href="https://colab.research.google.com/github/KIMCHEN99/llm-class/blob/main/01_rnn_lstm.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> |
| [02_bert_gpt.ipynb](02_bert_gpt.ipynb) | Self-Attention을 직접 계산하고 BERT의 문장 분류와 GPT의 문장 생성을 비교 | <a href="https://colab.research.google.com/github/KIMCHEN99/llm-class/blob/main/02_bert_gpt.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> |

GitHub에서 노트북을 열면 실행 결과까지 바로 볼 수 있습니다. 직접 실행하려면 Colab 버튼을 누르고 위에서부터 차례로 실행하면 됩니다.

## Conan Lens 앱 사용하기

**[Conan Lens 열기](https://conan-lens.vercel.app)**

Conan Lens는 명탐정 코난 TCG 카드를 모으는 사람을 위한 컬렉션 앱입니다. 카드 2,462종의 도감과 내 컬렉션 관리와 카드 교환 기능이 있고 AI 화면에서는 수업에서 배운 RAG로 질문에 답합니다.

1. 링크를 열고 회원가입을 누른 뒤 이메일과 비밀번호와 아이디와 닉네임을 정하면 바로 로그인됩니다. 이메일은 계정을 구분하는 아이디처럼 쓰여서 이메일 하나로 계정 하나만 만들 수 있습니다. 가입 없이 보려면 체험 모드로 둘러보기를 누릅니다.
2. 컬렉션 탭에서 가진 카드를 등록합니다.
3. 홈에서 AI에게 묻기를 누르고 질문합니다. AI 답변은 로그인한 상태에서만 열립니다.
4. AI 화면의 이 기기에서 AI 실행하기 카드에서 AI 켜기를 누르면 Qwen3-0.6B 언어 모델을 한 번 내려받아 브라우저 안에서 직접 실행합니다. 약 550MB라서 처음에는 몇 분 걸리고 다음부터는 바로 켜집니다. 이때부터는 서버가 공식 자료만 찾아 주고 답은 내 브라우저 안의 모델이 씁니다. 모델을 켜지 않았거나 모델의 답이 근거와 맞지 않으면 공식 자료 원문을 출처와 함께 보여 줍니다. 답변 아래 표시를 보면 어느 쪽으로 답했는지 알 수 있습니다.

AI는 질문의 종류에 따라 두 가지 방법으로 답합니다. 내가 못 모은 카드가 몇 종인지처럼 숫자로 답해야 하는 질문은 언어 모델에게 맡기지 않고 내 컬렉션 표에서 직접 계산합니다. 게임 규칙이나 상품 설명처럼 문장 자료가 필요한 질문은 관련 문서를 찾아 질문과 함께 언어 모델에 넣고 답을 만든 뒤 답이 문서와 맞는지 다시 확인합니다. 모델이 학습하지 않은 내 자료를 입력으로 넣어 주는 이 방식이 RAG이고 2부에서 본 GPT의 다음 토큰 생성이 마지막 답변을 만듭니다.

앱 화면과 카드 이미지는 Vercel에 올려 두어 언제든 열 수 있고 언어 모델은 사용하는 사람의 브라우저 안에서 돌아가므로 개발자 PC가 꺼져 있어도 AI가 동작합니다. 유료 판매와 결제 기능은 서버에서 막아 두었습니다.
