# Stable Diffusion 1.5 이미지 생성 추론 실습

14주차 이미지 생성 실습으로, 사전학습 SD1.5의 가중치를 고정하고 프롬프트·추론 단계·가이던스를 비교했다. **2026-12-06 Colab CLI의 Tesla T4에서 실제 생성한 15장**과 재현성 확인 1장을 공개한다. 외부 입력 사진과 추가 학습은 사용하지 않았다.

상세 프롬프트의 30단계·가이던스 7.5 조건(D)은 고정 상품 브리프에 대한 CLIP 코사인이 평균 **0.375**, 생성 시간이 **6.31초**였다. 다만 이 조건에서도 흰 컵과 빨간 배경처럼 속성이 바뀐 결과가 나왔다. 코사인은 보조 유사도이며 상품 요구사항 충족이나 미적 품질을 보장하지 않는다.

[Colab에서 재실행](https://colab.research.google.com/github/choi0312/visionai-sd15-image-generation/blob/main/notebooks/colab_image_generation.ipynb) · [실험 설정](results/protocol.json) · [개별 결과](results/generations.json) · [환경](results/environment.json) · [독립 검산](results/verification.json)

## 모델과 입력

| 역할 | 체크포인트와 고정 revision | 라이선스 |
|---|---|---|
| 생성 | [stable-diffusion-v1-5/stable-diffusion-v1-5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14), `451f4fe16113bff5a5d2269ed5ad43b0592e9a14` | CreativeML OpenRAIL-M |
| 평가 | [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268), `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` | MIT, OpenAI CLIP 원본 라이선스 |

생성 체크포인트는 폐기된 Runway 배포본을 이어 제공하는 **공개 미러 배포본**이다. 자체 학습하거나 공식 Runway 운영 저장소라고 주장하지 않는다. 생성기의 텍스트 인코더는 CLIP ViT-L/14이며, 별도 평가기는 ViT-B/32다. 두 체크포인트는 이 실행에서 인증 토큰 없이 내려받았다. 가중치는 이 저장소에 재배포하지 않는다.

![실제 Hugging Face 모델 카드 상단 화면 발췌](figures/model_card_excerpt.png)

입력은 자체 작성한 아래 두 문장과 시드 `42, 123, 2026`이다. 데이터 분할·정답 사진·훈련 데이터셋은 없다.

```text
basic:
a ceramic mug

detailed:
a product photograph of a single matte red ceramic mug with one handle, centered on a plain white background, soft studio lighting

fixed evaluation brief:
A product photograph of a single red ceramic mug on a white background.
```

평가 문장은 모든 이미지에서 동일하다. 기본 문장에는 빨간색·흰 배경 요구가 빠져 있다. 따라서 이 비교는 같은 의미의 문장을 바꿔 쓰는 효과가 아니라 **요구사항을 구체적으로 명시하는 효과**를 포함한다. 상세 문장은 색·배경·조명 등 여러 요소를 함께 추가하므로 각 단어의 기여를 분리할 수 없다.

## 비교 조건과 실제 결과

| 조건 | 문장 | DDIM 단계 | 가이던스 | 전체 생성 시간(초) | 고정 브리프 CLIP 코사인 |
|---|---|---:|---:|---:|---:|
| A | basic | 10 | 7.5 | 2.23 ± 0.05 | 0.264 ± 0.055 |
| B | basic | 30 | 7.5 | 6.39 ± 0.18 | 0.303 ± 0.036 |
| C | detailed | 10 | 7.5 | 2.24 ± 0.06 | 0.342 ± 0.014 |
| D | detailed | 30 | 7.5 | 6.31 ± 0.08 | 0.375 ± 0.010 |
| E | detailed | 30 | 3.0 | 6.29 ± 0.16 | 0.350 ± 0.018 |

평균 ± **표본 표준편차**(ddof=1), 조건마다 n=3 시드다. 오차 막대는 신뢰구간이 아니다. 시드마다 한 번씩 측정했으므로 정밀한 반복 지연시간 벤치마크로 해석하지 않는다. 2단계 워밍업 1회와 D·시드42의 재현성 확인 1회는 위 집계에서 제외했다.

시간은 `torch.cuda.synchronize()`로 감싼 전체 파이프라인 호출이다. 텍스트 인코딩·U-Net 노이즈 제거·VAE 복원·안전 검사·PIL 후처리를 포함한다. 다운로드·모델 로드·PNG 저장·CLIP 평가·중간 잠재 복호화 시간은 제외한다. 15개 작업은 `random.Random(314159)`로 순서를 섞었다.

![시드42의 A~D 실제 합성 결과](figures/prompt_step_grid.png)

위 시드42는 실험 전에 정한 예시다. 가장 높은 점수의 이미지를 골라 넣지 않았다. A·B의 녹색 계열 컵은 기본 문장에는 허용되는 결과지만, 고정한 붉은 상품 브리프와는 어긋난다. C·D는 붉은색을 더 반영하며 배경·손잡이·잘림도 함께 확인해야 한다.

![조건별 코사인과 전체 파이프라인 시간](figures/condition_comparison.png)

같은 시드끼리의 코사인 차이는 C−A 평균 +0.078, D−B +0.072, D−C +0.033, D−E +0.025였다. 각 차이는 세 시드에서 모두 양수였으나 작은 단일 주제 관측이다. 다른 주제의 최적 설정이나 통계적 유의성을 주장하지 않는다. 전체 정밀 수치와 대응 차이는 [metrics.json](results/metrics.json)에 있다.

### CLIP 수치의 정의와 한계

평가기에서 얻은 이미지 특징 `v`와 고정 문장 특징 `t`를 각각 L2 정규화한 뒤 내적했다.

```text
cosine = dot(v, t) / (norm(v) * norm(t))
```

이론적 범위는 −1~1이다. CLIP의 `logit_scale`, ×100, ×2.5, 음수 절단을 적용하지 않았다. 따라서 표준화된 재척도 CLIPScore, 정확도, 확률 또는 미적 품질 점수로 부르지 않는다. 생성기와 평가기가 서로 다른 체크포인트여도 둘 다 CLIP 계열이므로 공통된 편향에서 자유로운 평가기는 아니다.

![D 조건의 세 시드 합성 결과](figures/seed_variation.png)

**D·시드2026**은 코사인 약 **0.385**에도 흰 컵·빨간 배경과 추가 식기처럼 보이는 물체가 있다. 붉은 컵·흰 배경의 속성 결합이 잘못된 사례다. 높은 유사도가 수량·색 배치·제품 충실성 검수를 대신하지 못한다. 별도 사람 평점 실험은 수행하지 않았다. FID는 비교할 실제 사진 분포가 없고, IS도 15장으로 불안정해 계산하지 않았다.

## 노이즈 제거 과정과 재현성

![실제 중간 잠재를 VAE로 복원한 화면](figures/denoising_trajectory.png)

D·시드42 재실행 중 초기 잠재와 10·20·30회 DDIM 갱신 후 잠재를 저장해 VAE로 복원했다. 위 이미지는 잡음이 남은 실제 `z_t`의 복호화이며 깨끗한 `x_0` 예측값이나 학습 곡선이 아니다. 30단계 경로의 10번째 중간 상태는 별도 10단계 완성 결과 C와 다르다. 총 단계 수를 바꾸면 DDIM 시간 격자가 달라진다. 마지막 복호화는 재실행 최종 RGB와 일치했다.

시드별 초기 잠재는 새 CPU `torch.Generator`로 float32 `torch.randn(1,4,64,64)`를 만든 뒤 fp16으로 변환했다. 같은 시드의 모든 조건에는 저장한 **동일 잠재 바이트를 복제**해 전달했다. DDIM `eta=0`, `init_noise_sigma=1`이었다. 네거티브 프롬프트는 항상 빈 문자열, 이미지 크기는 512×512, 배치는 1이었다.

같은 T4·버전·D 설정·시드42로 한 번 더 생성한 RGB는 원본과 완전히 일치했다.

| 확인 | 실제 값 |
|---|---|
| RGB 픽셀 완전 일치 | true |
| MAE, 채널 값 0~255 기준 | 0 |
| 최대 채널 차이 / 달라진 채널 수 | 0 / 0 |
| 두 RGB의 공통 SHA-256 | `0b7e514eb1594b30774b8bcb07c0bc4682072db42ffa36359bf8a67a1b5f325a` |

[재현 기록](results/reproducibility.json), [초기 잠재](results/initial_latents.npz), [중간 잠재](results/trajectory_latents.npz), [중간 단계·해시](results/trajectory.json)를 보관했다. 이 확인은 한 설정·같은 실행 환경에 한정된다. [Diffusers 재현성 문서](https://huggingface.co/docs/diffusers/v0.35.1/en/using-diffusers/reusing_seeds)처럼 다른 장치·라이브러리 릴리스에서 픽셀 일치를 보장하지 않는다.

### 독립 검산

[verify_results.py](experiments/verify_results.py)는 저장된 512차원 CLIP 특징을 Python float64 `math.fsum` 내적·노름으로 다시 계산했다. GPU 특징에서 계산한 저장 수치와 최대 절대 오차 **7.45×10⁻⁸**로 일치했다. 추론 자체를 독립 모델로 재실행한 검증은 아니다. 조건별 평균·표본 표준편차는 Python `statistics`로 확인했다. 15개 PNG·RGB 해시, 대응 시드의 초기 잠재, 재실행 픽셀 차이, 중간 잠재와 최종 복호화, 안전 검사 플래그 수도 확인했다. [검산 결과](results/verification.json)는 `passed`다.

## 실행 환경과 재실행

실제 실행은 **Google Colab CLI 0.8.0**, Tesla T4(15,360 MiB), Python 3.13.16, CUDA 13.0, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130이었다. Diffusers 0.35.1, Transformers 4.57.1, Accelerate 1.11.0, huggingface_hub 0.36.2를 사용했다. 생성은 fp16, CLIP 평가는 fp32, TF32는 끄고 결정적 알고리즘을 켰다. 일반 `AttnProcessor`의 eager bmm를 사용했고 xformers/flash attention을 사용하지 않았다. 생성 구간의 PyTorch 최대 할당량은 3,932,497,408바이트이며 전체 GPU·런타임 메모리 사용량은 아니다.

CUDA가 가능한 GPU와 호환되는 PyTorch가 설치된 환경에서:

```bash
git clone https://github.com/choi0312/visionai-sd15-image-generation.git
cd visionai-sd15-image-generation
python -m pip install -r requirements.txt
export VISIONAI_ROOT="$PWD"
python experiments/generate_and_evaluate.py
python experiments/analyze_and_plot.py
python experiments/verify_results.py
```

PyTorch는 CUDA 환경에 맞게 먼저 설치한다(평가기의 PyTorch 가중치 로드에는 torch≥2.6 필요). 저장된 환경을 정확히 재현하려면 [environment.json](results/environment.json)의 버전을 함께 맞춘다. 모델 캐시에 수 GB가 필요하다. 재실행은 `images/`, `results/`, `figures/`를 덮어쓰므로 원본 결과는 먼저 복사한다. 인증이 필요하지 않았으며 코드가 저장된 토큰을 암묵적으로 사용하지 않도록 설정했다.

Colab 노트북은 동일 스크립트를 다시 실행하는 편의용 문서다. **노트북 자체의 실행 이력은 없으며**, 공개 결과는 CLI가 새 Python 하위 프로세스에서 수행한 실행에서 회수했다. 작업 후 해당 GPU 런타임을 종료하고 활성 세션이 없음을 확인했다. [실행 증거 요약](results/execution_evidence.json)에는 실행 소스와 회수 압축 파일의 해시를 기록했다. 계정·인증·런타임 식별 정보가 있는 운영 로그는 공개하지 않는다.

도표는 회수한 결과로 로컬 Python 3.12.14, NumPy 2.5.5, Pillow 13.0.0, Matplotlib 3.11.2에서 제작했다([도표 환경](results/plot_environment.json)). 모델 카드 화면과 주요 API 발췌는 보조 설명 자료이며, API 그림은 변수명·줄바꿈을 편집한 요약이다.

## 전체 결과와 파일 구성

아래는 5조건×3시드의 **모든 본 실험 이미지**다. 원본 512×512 PNG는 [images/](images)에 있다. 모든 이미지는 AI 합성이며 실제 상품 사진이 아니다. 원본 PNG는 보정·선별·인페인팅하지 않았다. 비교 그림에는 크기 조정·패널 배치·라벨만 적용했다.

![15개 본 실험 결과 전체](figures/all_primary_outputs.png)

![시드42의 가이던스 7.5와 3.0](figures/guidance_comparison.png)

| 경로 | 내용 |
|---|---|
| `experiments/` | 실제 생성·평가 스크립트, 집계·도표, 독립 검산 |
| `notebooks/` | GPU 재실행용 Colab 노트북 |
| `images/` | 본 실험 15장, 재실행 1장, 중간 잠재 복호화 4장 |
| `results/` | 개별 측정, 집계, 환경·설정, 토크나이저·프로세서, 특징·잠재, 해시 |
| `figures/` | 실제 결과의 비교 그림과 모델 카드 화면 발췌 |
| `third_party/` | 모델과 라이브러리의 원본 라이선스 고지 |

## 적용 범위와 출처

상품 광고의 배경·구도 시안 탐색에 활용할 수 있다. 실제 제품의 색·로고·손잡이·개수는 상품 원본과 대조하고, 합성 표시와 검수 단계를 유지해야 한다. 업무 도입 평가는 채택 가능한 시안 비율·검수 및 수정 시간·계산 비용을 실제 표본에서 측정해야 한다. 여기서는 한 브리프·두 문장·세 시드만 살폈다.

안전 검사기를 유지했으며 15개 최종 결과의 플래그는 모두 false였다. 이것이 콘텐츠의 안전성·품질·권리 보장을 뜻하지 않는다. 사전학습 모델에는 편향·기억 재현·구성 오류가 있을 수 있다. 코드의 MIT 라이선스와 모델·출력의 조건은 구분한다. 상세 고지는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 있다.

- [SD1.5 모델 카드](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/README.md): 구조·사전학습·제약·공개 미러 출처.
- [Diffusers 0.35.1 Stable Diffusion text-to-image API](https://huggingface.co/docs/diffusers/v0.35.1/en/api/pipelines/stable_diffusion/text2img): 프롬프트·단계·가이던스·잠재 입력.
- [Diffusers 0.35.1 재현성](https://huggingface.co/docs/diffusers/v0.35.1/en/using-diffusers/reusing_seeds): CPU 난수와 환경별 재현성 범위.
- [OpenAI CLIP 모델 카드](https://huggingface.co/openai/clip-vit-base-patch32/blob/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/README.md), [공식 코드·라이선스](https://github.com/openai/CLIP): 평가 모델 출처. 여기의 고정 브리프 raw cosine 정의는 본 실험 코드에 명시했다.
- [CreativeML OpenRAIL-M 전문](https://huggingface.co/spaces/CompVis/stable-diffusion-license/blob/14d42d09bffd871b1666a084fc954a50cff72ac0/license.txt): 사용 제한과 출력 관련 조항.
