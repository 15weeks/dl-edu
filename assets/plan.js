/* DL-Edu 15장 계획. 차례 page, 왼쪽 메뉴, PLAN_KR.md / PLAN_EN.md가 모두 이 파일 하나에서 나온다
   DL-Edu 15-chapter plan. The home pages, the left menu and PLAN_KR.md / PLAN_EN.md all come from this one file */
"use strict";

/* 단계: 차례 page 지도의 열. "|"는 줄바꿈
   Stages: the columns of the home-page map. "|" is a line break */
const DLEDU_STAGES = [
  { ko: "① 출발", en: "① Starting out", ch: [1, 2] },
  { ko: "② neural network", en: "② Neural networks", ch: [3, 4] },
  { ko: "③ 잘 학습시키기", en: "③ Training well", ch: [5, 6, 7] },
  { ko: "④ 실전", en: "④ In practice", ch: [8, 9] },
  { ko: "⑤ 그림을 보는 구조", en: "⑤ Models for|images", ch: [10, 11, 12] },
  { ko: "⑥ sequence와 생성", en: "⑥ Sequences and|generation", ch: [13, 14, 15] }
];

/* 장마다: file(언어 표시 없는 이름), name(메뉴·지도에 쓰는 짧은 장 이름), topic(다루는 것), 목표, 절, 그림, 대응 Udemy 강의
   Per chapter: file (base name without language), name (short chapter name for the menu and map), topic (what it covers), goal, sections, figures, matching Udemy lectures
   절과 그림은 [한글, 영어] 짝 / sections and figures are [Korean, English] pairs */
const DLEDU_PLAN = [
  {
    n: 1, file: "ch01-intro", ready: true, adv: [11],
    name: { ko: "기초", en: "Foundations" },
    topic: { ko: "수학·통계·코드", en: "Math, statistics and code" },
    goal: { ko: "Deep learning이 쓰는 도구(vector, matrix, softmax, cross-entropy, 평균·variance, t-test, NumPy·PyTorch)를 손으로 계산하고 그림으로 움직여 본다.", en: "Compute by hand, and move in pictures, the tools deep learning uses: vectors, matrices, softmax, cross-entropy, mean and variance, the t-test, NumPy and PyTorch." },
    sections: [
      ["세상을 숫자로: scalar, vector, matrix, tensor", "Turning the world into numbers: scalar, vector, matrix, tensor"],
      ["transpose와 shape", "Transpose and shape"],
      ["dot product", "Dot product"],
      ["matrix 곱", "Matrix multiplication"],
      ["softmax", "Softmax"],
      ["log와 exp", "Log and exp"],
      ["entropy와 cross-entropy", "Entropy and cross-entropy"],
      ["min/max와 argmin/argmax", "Min/max and argmin/argmax"],
      ["평균, variance, standard deviation", "Mean, variance, standard deviation"],
      ["random sampling과 seed", "Random sampling and seeds"],
      ["t-test", "The t-test"],
      ["Python, NumPy, PyTorch 첫걸음 (broadcasting 포함)", "First steps in Python, NumPy, PyTorch (with broadcasting)"],
      ["Derivative 맛보기", "A first taste of derivatives"],
      ["Colab 실습: shape, softmax와 cross-entropy, seed", "Colab lab: shapes, softmax with cross-entropy, seeds"],
      ["정리와 약자 사전", "Summary and dictionary"]
    ],
    figures: [
      ["8×8 pixel 사진 칠하기 ↔ 숫자 matrix", "Paint an 8×8 picture ↔ its number matrix"],
      ["reshape: 같은 숫자 24개를 여러 shape로, (5, 5)는 error", "Reshape: the same 24 numbers in several shapes; (5, 5) is an error"],
      ["transpose 뒤집기 animation, matrix 곱 칸 고르기", "Transpose flip animation; pick a cell of a matrix product"],
      ["두 vector 끌기: dot product, 각도, 그림자", "Drag two vectors: dot product, angle, projection"],
      ["layer 하나: 입력 3개 → neuron 2개, W x + b를 차례로 계산", "One layer: 3 inputs → 2 neurons, W x + b step by step"],
      ["확률을 n번 곱하면 float64에서 0 (underflow), log를 더하면 남는다", "Multiplying probabilities hits 0 in float64 (underflow); adding logs does not"],
      ["softmax temperature, entropy·cross-entropy 곡선", "Softmax temperature; entropy and cross-entropy curves"],
      ["놀람 −ln p 막대, entropy = 놀람의 평균, cross-entropy = 정답의 놀람", "Surprise bars −ln p; entropy = average surprise; cross-entropy = surprise at the answer"],
      ["Variance 막대, sample 평균 histogram, t-test 시뮬레이터, 할선 → tangent line", "Variance bars, sample-mean histogram, t-test simulator, secant → tangent"]
    ],
    udemy: ""
  },
  {
    n: 2, file: "ch02-gradient-descent", ready: true,
    name: { ko: "Gradient descent", en: "Gradient descent" },
    topic: { ko: "Derivative, model이 배우는 방법", en: "Derivatives and how models learn" },
    goal: { ko: "학습 = loss를 줄이는 쪽으로 parameter를 조금씩 고치기. 이것을 derivative와 gradient descent로 이해한다.", en: "Learning = nudging parameters in the direction that lowers the loss. Understand this through derivatives and gradient descent." },
    sections: [
      ["model이 '배운다'는 것: parameter, loss, 학습 고리", "What 'learning' means: parameters, loss, the training loop"],
      ["Derivative의 직관과 다항식 derivative", "Derivative intuition and polynomials"],
      ["Derivative로 최솟값 찾기", "Finding minima with derivatives"],
      ["chain rule: 함수 안의 함수", "The chain rule: a function inside a function"],
      ["1D gradient descent", "Gradient descent in 1D"],
      ["learning rate: 걸음 크기 (배율 1 − 2η)", "The learning rate: step size (factor 1 − 2η)"],
      ["local minima와 saddle point", "Local minima and saddle points"],
      ["2D gradient descent와 gradient vector", "Gradient descent in 2D and the gradient vector"],
      ["vanishing·exploding gradient 맛보기", "Vanishing and exploding gradients (preview)"],
      ["Colab 실습: gradient descent를 손으로, 그리고 autograd로", "Colab lab: gradient descent by hand, then with autograd"]
    ],
    figures: [
      ["data에 직선 맞추기 + loss 곡선 L(w): 한 걸음씩 학습", "Fitting a line to data + the loss curve L(w): learning one step at a time"],
      ["Gradient 그래프 그리기: tangent line이 움직이며 f′를 그린다", "Drawing the slope graph: the moving tangent traces f′"],
      ["두 점을 잇는 직선이 tangent line이 된다 (h → 0)", "The line through two points becomes the tangent (h → 0)"],
      ["f′의 부호로 칠한 곡선과 부호 띠: 바닥과 꼭대기", "Curve coloured by the sign of f′ with a sign strip: bottoms and tops"],
      ["chain rule 자 세 개", "Three chain-rule rulers"],
      ["계산 그래프: 앞으로 밀기, 뒤로 배율 곱하기", "Computation graph: nudge forward, multiply back"],
      ["GD 한 걸음을 세 단계로", "One GD step in three stages"],
      ["1D loss 곡선 위를 굴러가는 공 (공 끌기, learning rate slider)", "A ball rolling down a 1D loss curve (drag the ball, learning-rate slider)"],
      ["learning rate 네 개 비교, 걸음마다 x", "Four learning rates side by side; x at each step"],
      ["local minimum 시작점 지도, saddle point 등고선", "Start-point map for a local minimum; saddle-point contour map"],
      ["partial derivative = 한 변수를 고정하고 자른 곡선의 gradient", "Partial derivative = slope of a slice with one variable fixed"],
      ["2D 등고선 위 gradient 화살표와 경로 (ascent 비교)", "Gradient arrows and the path on a 2D contour map (compare with ascent)"],
      ["Layer마다 곱해지는 gradient 막대 (vanishing, exploding)", "Gradient bars multiplied layer by layer (vanishing, exploding)"]
    ],
    udemy: ""
  },
  {
    n: 3, file: "ch03-neural-networks", ready: true,
    name: { ko: "ANN - I", en: "ANN - I" },
    topic: { ko: "perceptron에서 backprop까지", en: "From the perceptron to backprop" },
    goal: { ko: "neuron 하나 → layer → neural network. forward, loss, backprop 계산을 작은 network에서 숫자로 따라간다.", en: "One neuron → a layer → a network. Follow forward pass, loss and backprop with numbers on a tiny network." },
    sections: [
      ["Artificial neural network란, 생물 neuron과 비교", "What an ANN is, compared with biological neurons"],
      ["perceptron과 ANN 구조", "The perceptron and ANN architecture"],
      ["기하로 보는 ANN: 경계선 긋기", "A geometric view: drawing decision boundaries"],
      ["forward propagation: shape 따라가기", "Forward propagation: following the shapes"],
      ["error, loss, cost", "Errors, loss and cost"],
      ["backpropagation: chain rule을 layer마다", "Backpropagation: the chain rule layer by layer"],
      ["작은 network를 손으로 한 번 학습하기", "Training a tiny network by hand, one step"],
      ["PyTorch로 같은 계산 (nn.Linear, autograd)", "The same in PyTorch (nn.Linear, autograd)"],
      ["Colab 실습: neuron 하나에서 XOR까지", "Colab lab: from one neuron to XOR"]
    ],
    figures: [
      ["생물 neuron과 인공 neuron 대응 그림", "Biological and artificial neurons side by side"],
      ["neuron 하나 계산기: 입력·weight·b slider, step vs sigmoid", "One-neuron calculator: input, weight and bias sliders; step vs sigmoid"],
      ["z를 높이로: 경계선과 평행한 같은 z의 선, 선을 따라 / w 방향으로 걷기, 점 q 끌기", "z as a height: lines of equal z parallel to the boundary, walk along the line or along w, drag a point q"],
      ["perceptron 경계선: w 끌기, perceptron 학습 규칙 animation, XOR에서 실패", "Perceptron boundary: drag w, animated perceptron learning rule, failure on XOR"],
      ["2-2-1 network forward 계산 한 단계씩 (matrix와 shape)", "2-2-1 forward pass step by step (matrices and shapes)"],
      ["BCE loss 곡선과 sample 4개의 cost", "BCE loss curves and the cost of four samples"],
      ["chain rule 한 길: L에서 weight 하나까지 거꾸로, 곱하는 것과 누적 곱", "One chain-rule path: from L back to one weight, the factors and their running product"],
      ["backprop 한 단계씩: δ가 거꾸로 흐른다", "Backprop step by step: δ flowing backwards"],
      ["gradient 확인: parameter 하나를 Δ만큼 바꾼 실제 loss와 gradient 직선", "Gradient check: the real loss when one parameter moves by Δ vs the gradient's straight line"],
      ["같은 sample로 학습 한 바퀴씩: forward → loss → backprop → 고치기 (9개 모두 vs W₂만)", "One training loop at a time on one sample: forward → loss → backprop → update (all 9 vs only W₂)"],
      ["2-h-1 network를 직접 학습: 경계, hidden neuron의 선, loss 곡선", "Train a 2-h-1 network live: boundary, hidden neurons' lines, loss curve"]
    ],
        udemy: ""
  },
  {
    n: 4, file: "ch04-ann-practice", ready: true,
    name: { ko: "ANN - II", en: "ANN - II" },
    topic: { ko: "Regression, 분류, 깊이와 너비", en: "Regression, classification, depth and breadth" },
    goal: { ko: "Regression과 분류를 실제로 학습시키고, layer 수와 unit 수가 결과를 어떻게 바꾸는지 본다.", en: "Train regression and classification models, and see how the number of layers and units changes the result." },
    sections: [
      ["ANN으로 regression (gradient 바꿔 보기)", "Regression with an ANN (changing the slope)"],
      ["두 무리 분류: 2 class", "Classifying two groups: two classes"],
      ["learning rate 비교", "Comparing learning rates"],
      ["multilayer와 nonlinearity: 선형 layer만 쌓으면 하나로 줄어든다", "Multilayer and nonlinearity: stacked linear layers collapse into one"],
      ["다중 출력: iris 3 class", "Multi-output: three iris classes"],
      ["hidden unit 수, depth vs breadth, parameter 수 세기", "Hidden units, depth vs breadth, counting parameters"],
      ["Sequential vs class로 model 정의", "Defining models with Sequential vs class"],
      ["DL model은 이해할 수 있나", "Are deep learning models understandable?"],
      ["Colab 실습: 곡선 맞히기, layer 합치기, iris", "Colab lab: fitting a curve, merging layers, iris"]
    ],
    figures: [
      ["Regression: 직선 하나를 학습, MSE와 r 비교 (slope·noise slider)", "Regression: train one line, compare MSE and r (slope and noise sliders)"],
      ["r² = 직선이 줄인 몫: 평평한 선에서 가장 잘 맞는 직선으로 돌리며 Var(y) 막대 나누기", "r² = the share the line removes: turn from the flat line to the best line and split the Var(y) bar"],
      ["두 무리: 거리 d를 바꾸면 다시 학습하는 경계와 accuracy 곡선, 한계 Φ(d/2) 점선", "Two groups: boundary retrained for each distance d, the accuracy curve and the ceiling Φ(d/2) dashed"],
      ["learning rate 실험 (PyTorch 28개 × seed 5개) + 직접 한 번 학습", "Learning-rate experiment (PyTorch, 28 rates × 5 seeds) + one live run"],
      ["선형 layer 두 개 = matrix 하나 (W₂W₁ 계산 animation)", "Two linear layers = one matrix (animated W₂W₁)"],
      ["격자가 두 layer를 지나며: activation 없음 / ReLU / tanh, matrix 하나로 보낸 결과와 비교", "A grid passing through two layers: no activation / ReLU / tanh, compared with one merged matrix"],
      ["원 모양 data: activation 없는 2-8-8-1 vs ReLU 2-8-8-1을 함께 학습", "Circle data: train a 2-8-8-1 with no activation and a ReLU 2-8-8-1 side by side"],
      ["softmax와 cross-entropy 계산기: 점수 z → e^z → p, loss = −ln p", "Softmax and cross-entropy calculator: score z → e^z → p, loss = −ln p"],
      ["iris 3 class 경계와 누른 점의 softmax 막대", "Iris three-class boundary and softmax bars at a clicked point"],
      ["parameter 계산기, 깊이 × 너비 시험 accuracy 격자 (spiral)", "Parameter counter and a depth × width test-accuracy grid (spiral)"],
      ["forward 따라가기: 꽃 4송이 batch의 모양 변화와 Sequential·class code의 같은 단계", "Follow the forward pass: a batch of four flowers changing shape, the same step in the Sequential and class code"],
      ["학습한 iris network의 weight 그림과 matrix", "Weights of the trained iris network as a diagram and matrices"],
      ["hidden neuron 하나씩: 꽃잎 평면 위 tanh 값, h = 0 직선, 세 출력 weight", "One hidden neuron at a time: its tanh value over the petal plane, the line h = 0, its three output weights"]
    ],
        udemy: ""
  },
  {
    n: 5, file: "ch05-overfitting-regularization", ready: true, adv: [8],
    name: { ko: "Overfitting", en: "Overfitting" },
    topic: { ko: "overfitting, cross-validation, regularization", en: "Overfitting, cross-validation and regularization" },
    goal: { ko: "train 성적과 test 성적이 왜 갈라지는지 보고, data를 나누는 법(cross-validation)과 막는 법(dropout, L1/L2)을 익힌다.", en: "See why training and test scores drift apart, then learn how to split data (cross-validation) and how to prevent it (dropout, L1/L2)." },
    sections: [
      ["overfitting과 generalization", "Overfitting and generalization"],
      ["train, dev(validation), test 나누기", "Splitting into train, dev (validation) and test"],
      ["cross-validation (k-fold)", "Cross-validation (k-fold)"],
      ["scikit-learn과 DataLoader로 나누기, regression의 cross-validation", "Splitting with scikit-learn and DataLoader; cross-validation for regression"],
      ["regularization의 개념", "Regularization: the idea"],
      ["train()과 eval() mode", "train() and eval() modes"],
      ["dropout", "Dropout"],
      ["L1, L2 weight regularization", "L1 and L2 weight regularization"],
      ["Colab 실습: overfitting을 만들고 줄이기", "Colab lab: make overfitting, then reduce it"]
    ],
    figures: [
      ["처음 보는 점을 하나씩 넣으며 degree 1·3·14의 시험 오차 보기", "Drop unseen points one by one and watch the test error of degree 1, 3 and 14"],
      ["다항식 degree slider: 맞춘 곡선과 학습·시험 오차의 U자", "Polynomial degree slider: fitted curve and the U-shaped train/test errors"],
      ["data 100개를 train·dev·test로 나누는 그림", "100 samples split into train, dev and test"],
      ["실력이 같은 model 20개 중 test 1등을 고르면 점수가 부풀려진다", "Picking the test winner among 20 equally skilled models inflates its score"],
      ["k-fold 나누기 animation과 degree마다 검증 오차", "k-fold split animation and the validation error per degree"],
      ["random_split과 DataLoader: epoch마다 다시 섞이는 batch", "random_split and DataLoader: batches reshuffled every epoch"],
      ["ridge λ slider: degree 14 곡선이 얌전해진다", "Ridge λ slider: the degree-14 curve calms down"],
      ["같은 λ에서 coefficient 막대와 J 안의 data 항 · penalty 항 몫", "At the same λ: coefficient bars and the shares of the data and penalty terms in J"],
      ["train() / eval() 스위치: 같은 입력의 출력 기록", "train() / eval() switch: output record for the same input"],
      ["dropout: 학습 step마다 꺼지는 neuron, dropout 있고 없이 나란히 학습", "Dropout: neurons switched off each step; training with and without dropout side by side"],
      ["L1 마름모 vs L2 원: 등고선과 해의 경로", "L1 diamond vs L2 circle: contours and solution paths"]
    ],
    udemy: ""
  },
  {
    n: 6, file: "ch06-activation-loss-normalization", ready: true, adv: [6],
    name: { ko: "Activation·Loss", en: "Activation & Loss" },
    topic: { ko: "activation function, loss function, normalization", en: "Activation functions, loss functions and normalization" },
    goal: { ko: "Layer 사이의 nonlinearity(activation), 틀린 정도를 재는 방법(loss), 숫자 크기를 맞추는 방법(normalization)을 고르는 기준을 세운다.", en: "Learn how to choose the nonlinearity between layers (activation), the measure of error (loss), and how to put numbers on a common scale (normalization)." },
    sections: [
      ["activation function: sigmoid, tanh, ReLU 계열", "Activation functions: sigmoid, tanh, the ReLU family"],
      ["activation의 gradient와 vanishing gradient", "Slopes of activations and vanishing gradients"],
      ["loss function: MSE, BCE, cross-entropy", "Loss functions: MSE, BCE, cross-entropy"],
      ["Output layer와 loss 짝 맞추기 (PyTorch 이름까지)", "Matching the output layer to the loss (with PyTorch names)"],
      ["data normalization: z-score, min-max", "Data normalization: z-score, min-max"],
      ["batch normalization", "Batch normalization"],
      ["예제 data: wine quality", "Worked dataset: wine quality"],
      ["Colab 실습: activation, loss, normalization을 code로", "Colab lab: activation, loss and normalization in code"]
    ],
    figures: [
      ["activation 탐색기: 함수와 gradient를 나란히 (sigmoid, tanh, ReLU, LeakyReLU, ELU, GELU)", "Activation explorer: function and slope side by side (sigmoid, tanh, ReLU, LeakyReLU, ELU, GELU)"],
      ["hidden layer 10개 network의 layer별 gradient 크기", "Gradient size per layer in a 10-hidden-layer network"],
      ["sigmoid vs ReLU: hidden layer 10개 network를 학습하면 (loss 곡선과 경계)", "Sigmoid vs ReLU: training a 10-hidden-layer network (loss curves and boundaries)"],
      ["MSE vs cross-entropy: 같은 예측의 loss와 고치는 힘", "MSE vs cross-entropy: loss and push for the same prediction"],
      ["같은 틀린 예측에서 MSE와 cross-entropy로 GD 걷기 (p > 0.5까지 걸음 수)", "GD from the same wrong prediction with MSE vs cross-entropy (steps to p > 0.5)"],
      ["logit z가 loss 함수 안으로: 문제별 흐름 (regression, 2 class, K class, label 여러 개)", "The logit z flows into the loss: per task (regression, 2 classes, K classes, multi-label)"],
      ["float32에서 BCELoss(sigmoid(z)) vs BCEWithLogitsLoss(z) (Advanced 상자)", "BCELoss(sigmoid(z)) vs BCEWithLogitsLoss(z) in float32 (Advanced box)"],
      ["z-score와 min-max를 두 단계로: feature 두 개의 값 100개", "z-score and min-max in two steps: 100 values of two features"],
      ["normalization 전후 loss 등고선과 GD 경로 (길쭉 → 둥글게)", "Loss contours and GD paths before and after normalization (stretched → round)"],
      ["batch normalization: batch마다 평균·variance 맞추기와 γ, β", "Batch normalization: per-batch mean and variance, then γ and β"],
      ["wine quality: feature 크기와 normalization 전후 시험 accuracy", "Wine quality: feature sizes and test accuracy before and after normalization"]
    ],
    udemy: ""
  },
  {
    n: 7, file: "ch07-optimizers", ready: true, adv: [5],
    name: { ko: "Optimizer", en: "Optimizer" },
    topic: { ko: "mini-batch, optimizer, learning rate", en: "Mini-batches, optimizers and learning rate" },
    goal: { ko: "gradient descent를 실제로 빠르고 안정되게 만드는 방법: mini-batch, momentum, Adam, learning rate schedule.", en: "What makes gradient descent fast and stable in practice: mini-batches, momentum, Adam, learning-rate schedules." },
    sections: [
      ["mini-batch 학습과 batch 크기", "Mini-batch training and batch size"],
      ["SGD와 momentum", "SGD and momentum"],
      ["RMSprop과 Adam", "RMSprop and Adam"],
      ["optimizer 비교", "Comparing optimizers"],
      ["Adam + L2 (weight decay)", "Adam with L2 (weight decay)"],
      ["learning rate decay와 schedule", "Learning-rate decay and schedules"],
      ["hyperparameter 고르는 법", "How to choose hyperparameters"],
      ["Colab 실습: batch의 흔들림, optimizer, schedule", "Colab lab: batch wobble, optimizers, schedules"]
    ],
    figures: [
      ["batch 크기에 따른 gradient 흔들림과 3 epoch 경로", "Gradient wobble by batch size, and the path over 3 epochs"],
      ["batch B개의 평균 g_B와 B마다 잰 흔들림 (1/√B)", "The batch mean g_B and the wobble measured per B (1/√B)"],
      ["길쭉한 골짜기에서 SGD vs momentum (β slider)", "SGD vs momentum in a long valley (β slider)"],
      ["속도 v가 쌓는 무게 βᵏ: 같은 방향, 번갈아, t = 30에서 바뀜 (β slider)", "Weights βᵏ in the velocity v: same direction, alternating, flip at t = 30 (β slider)"],
      ["Adam 한 걸음씩: 방향마다 g, m̂, √v̂, 걸음", "Adam step by step: g, m̂, √v̂ and the step per direction"],
      ["같은 골짜기에서 RMSprop, Adam", "RMSprop and Adam in the same valley"],
      ["굽은 골짜기 위 optimizer 경주 + moons network 학습 비교", "Optimizer race on a curved valley + training comparison on a moons network"],
      ["Adam + L2 vs AdamW: weight가 줄어드는 비율", "Adam + L2 vs AdamW: how fast weights shrink"],
      ["learning rate schedule 그래프 (계단, 지수, cosine, warmup)", "Learning-rate schedule plots (step, exponential, cosine, warmup)"],
      ["흔들리는 gradient에서 η 고정 vs schedule (자취와 loss)", "Fixed η vs a schedule with noisy gradients (track and loss)"],
      ["hyperparameter 찾기: 격자 vs 무작위", "Searching hyperparameters: grid vs random"],
      ["η를 보통 눈금 vs log 눈금으로 20개씩 뽑기", "Drawing 20 values of η on a plain scale vs a log scale"]
    ],
    udemy: ""
  },
  {
    n: 8, file: "ch08-ffn-data-gpu", ready: true, adv: [5],
    name: { ko: "FFN", en: "FFN" },
    topic: { ko: "MNIST, data 다루기, GPU", en: "MNIST, handling data, GPUs" },
    goal: { ko: "손글씨 숫자 분류로 FFN 하나를 끝까지 만들고, data를 다루는 실전 문제(불균형, augmentation, 저장, GPU)를 푼다.", en: "Build one FFN end to end on handwritten digits, then handle real data problems: imbalance, augmentation, saving, GPUs." },
    sections: [
      ["fully-connected·feedforward network", "Fully-connected feedforward networks"],
      ["MNIST 숫자 분류 (binarize, normalize)", "Classifying MNIST digits (binarize, normalize)"],
      ["학습 전후 weight distribution", "Weight distributions before and after learning"],
      ["scrambled·shifted MNIST: FFN이 못 보는 것", "Scrambled and shifted MNIST: what an FFN cannot see"],
      ["universal approximation theorem", "The universal approximation theorem"],
      ["Dataset과 DataLoader의 구조, data 크기와 network 크기", "Anatomy of Dataset and DataLoader; data size vs network size"],
      ["unbalanced data, oversampling, noise·feature augmentation", "Unbalanced data, oversampling, noise and feature augmentation"],
      ["model 저장·불러오기, 가장 좋은 model 남기기, GPU 쓰기", "Saving and loading models, keeping the best one, using the GPU"],
      ["Colab 실습: FFN으로 숫자 읽기, 섞기와 밀기, 가장 좋은 model", "Colab lab: read digits with an FFN, scramble vs shift, keep the best model"]
    ],
    figures: [
      ["28×28 사진을 784칸 한 줄로 펼치는 animation", "Animation unrolling a 28×28 picture into a line of 784 cells"],
      ["숫자를 그리면 page 안의 MNIST network(196-64-10, 95.8%)가 확률을 낸다", "Draw a digit and the MNIST network inside the page (196-64-10, 95.8%) gives probabilities"],
      ["hidden neuron 하나 = 곱 196개의 합", "One hidden neuron = a sum of 196 products"],
      ["학습 전후 weight distribution과 hidden neuron의 weight 무늬", "Weight distribution before and after training, and hidden neurons' weight patterns"],
      ["pixel 섞기, 옆으로 밀기와 accuracy 곡선", "Scrambled pixels, sideways shifts and the accuracy curve"],
      ["같은 neuron에서 섞기 vs 밀기", "Scramble vs shift seen by one neuron"],
      ["universal approximation: sigmoid 계단 N개로 곡선 흉내", "Universal approximation: imitating a curve with N sigmoid steps"],
      ["Dataset → DataLoader → batch", "Dataset → DataLoader → batch"],
      ["data 수 × network 너비의 시험 accuracy", "Test accuracy by data size × network width"],
      ["불균형 data와 oversampling, augmentation 미리보기", "Unbalanced data and oversampling; augmentation preview"],
      ["label을 지키는 변형인가? (돌리기)", "Does the change keep the label? (rotation)"],
      ["epoch마다 학습·dev accuracy와 가장 좋은 model", "Training and dev accuracy per epoch and the best model"],
      ["model과 data를 같은 device로", "Model and data on the same device"]
    ],
    udemy: ""
  },
  {
    n: 9, file: "ch09-metrics-weights", ready: true, adv: [7],
    name: { ko: "Metrics·Init", en: "Metrics & Init" },
    topic: { ko: "성능 측정과 weight 초기화", en: "Measuring performance and weight initialization" },
    goal: { ko: "Accuracy 하나로는 안 보이는 것(precision, recall, F1)을 재고, 처음 weight를 어떻게 정해야 학습이 잘 되는지 본다.", en: "Measure what accuracy alone hides (precision, recall, F1), and see how the starting weights decide whether training works." },
    sections: [
      ["틀림 두 가지: confusion matrix", "Two kinds of error: the confusion matrix"],
      ["accuracy, precision, recall, F1", "Accuracy, precision, recall, F1"],
      ["group 크기가 다를 때의 metric", "Metrics when group sizes differ"],
      ["계산 시간, test가 train보다 좋을 때", "Computation time; when test beats train"],
      ["weight matrix 크기 읽기", "Reading weight-matrix sizes"],
      ["weight 초기화가 중요한 이유", "Why weight initialization matters"],
      ["Xavier와 Kaiming 초기화", "Xavier and Kaiming initialization"],
      ["weight freeze와 학습에 따른 weight 변화", "Freezing weights; how weights change during learning"],
      ["FFN 프로젝트 3개 (덧셈기, 심장병 예측, 빠진 값 채우기)", "Three FFN projects (adding machine, heart disease, missing-data interpolation)"],
      ["Colab 실습: metric, 초기화, freeze", "Colab lab: metrics, initialization, freezing"]
    ],
    figures: [
      ["sample 20개를 하나씩 confusion matrix 칸에 넣기", "Drop 20 samples one by one into the confusion-matrix cells"],
      ["Threshold slider → 두 점수 distribution과 confusion matrix", "Threshold slider → two score distributions and the confusion matrix"],
      ["precision은 열, recall은 행: threshold −1·0·1과 F1 vs 평균 막대", "Precision reads a column, recall a row: thresholds −1, 0, 1 and F1 vs average bars"],
      ["Threshold에 따른 accuracy, precision, recall, F1 곡선", "Accuracy, precision, recall and F1 curves against the threshold"],
      ["Positive 비율에 따른 metric 막대 (드문 positive)", "Metric bars as positives become rare"],
      ["1000개를 한 칸씩: 드문 positive에서 경보가 거의 false alarm (threshold slider)", "1000 samples as squares: with rare positives almost every alarm is false (threshold slider)"],
      ["dropout이 있으면 학습 중 loss 기록이 test보다 나빠 보인다", "With dropout the running training loss looks worse than test"],
      ["nn.Linear(4, 3).weight의 shape 읽기, neuron(행)을 골라 W x의 한 칸 계산", "Reading the shape of nn.Linear(4, 3).weight; pick a neuron (row) and compute one entry of W x"],
      ["같은 값 초기화 vs 무작위 초기화 (대칭), 초기화 크기에 따른 layer별 activation histogram", "Equal vs random initialization (symmetry); per-layer activation histograms by init size"],
      ["hidden neuron 4개의 weight 경로: 같은 값 vs 무작위", "Weight paths of 4 hidden neurons: equal vs random start"],
      ["Xavier vs Kaiming: layer 20개 동안 신호 크기", "Xavier vs Kaiming: signal size over 20 layers"],
      ["layer별 weight 변화와 layer 1 freeze", "Weight change per layer, and freezing layer 1"],
      ["FFN 프로젝트: 덧셈기, 심장병, 빠진 값", "FFN projects: an adder, heart disease, missing values"]
    ],
    udemy: ""
  },
  {
    n: 10, file: "ch10-autoencoders", ready: true, adv: [6],
    name: { ko: "Autoencoder", en: "Autoencoder" },
    topic: { ko: "autoencoder와 latent 공간", en: "Autoencoders and latent space" },
    goal: { ko: "압축했다가 다시 푸는 network로 denoising, 가려진 부분 복원, latent 공간을 이해한다. 15장 diffusion으로 가는 다리.", en: "Use networks that compress and rebuild to remove noise, restore occlusions and understand latent space. A bridge to diffusion in chapter 15." },
    sections: [
      ["autoencoder: 압축하고 다시 풀기", "Autoencoders: compress, then rebuild"],
      ["denoising autoencoder", "Denoising autoencoders"],
      ["bottleneck에 unit 몇 개가 필요한가", "How many units the bottleneck needs"],
      ["가려진 부분 복원 (occlusion)", "Restoring occluded parts"],
      ["latent code와 latent 공간", "The latent code and latent space"],
      ["tied weights", "Tied weights"],
      ["생성 model로 가는 다리: latent에서 새 그림", "Bridge to generative models: new images from latent space"],
      ["Colab 실습: bottleneck 크기, denoising, latent 사이 걷기", "Colab lab: bottleneck size, denoising, walking in latent space"]
    ],
    figures: [
      ["그림 하나가 196 → 64 → 16 → 64 → 196을 지나는 길과 pixel별 오차", "One picture passing 196 → 64 → 16 → 64 → 196, with the per-pixel error"],
      ["원래 → 16개 code 막대 → 복원 (숫자 6개씩)", "Original → 16-number code bars → rebuilt (6 digits at a time)"],
      ["학습 쌍 만들기: 원래 → noise → clip → 줄 지우기 → network 출력", "Building a training pair: original → noise → clip → erased rows → network output"],
      ["noise slider와 denoising 결과", "Noise slider and the denoised result"],
      ["bottleneck 크기 vs 복원 오차 곡선과 복원 모습 (k 고르기, ▶ k 키우기)", "Bottleneck size vs reconstruction error, with rebuilt digits (pick k, ▶ grow k)"],
      ["가릴 줄을 고르는 slider와 복원 결과", "Sliders choosing which rows to hide, and the restored digit"],
      ["2D latent 공간 탐색기: 점을 누르면 decoder가 그린 숫자", "2D latent-space explorer: click a point, see the decoded digit"],
      ["tied weights 구조 그림과 MSE·parameter 비교", "Tied-weights diagram with MSE and parameter comparison"],
      ["latent 직선 interpolation과 무작위 점 decoding", "Straight-line interpolation in latent space and decoding random points"],
      ["어디서 뽑나: 네모 안 아무 곳 vs code 무리 근처, 빈 곳 세기", "Where to sample: anywhere in the square vs near the code clusters, counting empty spots"]
    ],
    udemy: ""
  },
  {
    n: 11, file: "ch11-cnn", ready: true, adv: [4],
    name: { ko: "CNN - I", en: "CNN - I" },
    topic: { ko: "convolution과 pooling", en: "Convolution and pooling" },
    goal: { ko: "kernel이 사진 위를 미끄러지며 feature를 찾는 방법과 CNN의 shape 계산을 손으로 따라간다.", en: "Follow by hand how a kernel slides over an image to find features, and how shapes flow through a CNN." },
    sections: [
      ["convolution의 개념: kernel이 미끄러진다", "Convolution: a kernel sliding over the image"],
      ["feature map과 kernel", "Feature maps and kernels"],
      ["stride, padding과 출력 크기 공식", "Stride, padding and the output-size formula"],
      ["transpose convolution", "Transpose convolution"],
      ["max·mean pooling, pool이냐 stride냐", "Max and mean pooling; pool or stride?"],
      ["표준 CNN 구조와 shape 따라가기", "The canonical CNN and following its shapes"],
      ["CNN으로 MNIST, Gaussian 분류, feature map 들여다보기", "Classifying MNIST and Gaussians; looking inside feature maps"],
      ["image transform과 custom DataLoader", "Image transforms and custom DataLoaders"],
      ["CNN 설계 연습: EMNIST, CIFAR10, FMNIST", "Design practice: EMNIST, CIFAR10, FMNIST"],
      ["Colab 실습: convolution 한 번, 출력 크기, 옮긴 숫자", "Colab lab: one convolution, output sizes, shifted digits"]
    ],
    figures: [
      ["convolution animation: 7×7 위를 미끄러지는 3×3 kernel과 칸별 곱셈", "Convolution animation: a 3×3 kernel sliding over 7×7, with the cell-by-cell products"],
      ["conv 3×3 vs Linear: 출력 한 칸이 쓰는 입력과 weight (weight 공유, 10 vs 1,250)", "Conv 3×3 vs Linear: the inputs and weights one output cell uses (weight sharing, 10 vs 1,250)"],
      ["kernel 숫자를 바꿔 edge·blur 만들기 (실제 숫자에), 학습한 CNN의 kernel 8개와 feature map", "Edit kernel numbers to make edges or blur (on a real digit); the trained CNN's 8 kernels and feature maps"],
      ["입력 channel 3장 × kernel의 판 3장 + bias → 출력 한 칸 (kernel 2개, 한 칸씩)", "3 input channels × a kernel's 3 slices + bias → one output cell (2 kernels, cell by cell)"],
      ["stride·padding을 넣으면 출력 크기를 그리는 계산기", "Stride/padding calculator that draws the output size"],
      ["transpose convolution: 한 칸씩 kernel을 찍어 더하기", "Transpose convolution: stamping the kernel one cell at a time"],
      ["pooling 전후 비교 (max vs mean, 28 → 14 → 7)", "Before and after pooling (max vs mean, 28 → 14 → 7)"],
      ["세로 획을 옆으로 옮기기: 8×8 → max pool 4×4 → 2×2에서 바뀐 칸", "Shifting a vertical stroke: changed cells in 8×8 → max pool 4×4 → 2×2"],
      ["CNN shape pipeline 그림 (layer마다 (C, H, W)와 parameter)", "CNN shape pipeline with (C, H, W) and parameters at every layer"],
      ["receptive field: layer의 칸 하나가 보는 입력 범위 (5 → 6 → 14 → 16)", "Receptive field: the input region one cell of a layer sees (5 → 6 → 14 → 16)"],
      ["숫자 그리기 → CNN 확률과 둘째 layer feature map, 옮긴 숫자 accuracy CNN vs FFN, Gaussian 폭 예", "Draw a digit → CNN probabilities and layer-2 feature maps; shifted-digit accuracy CNN vs FFN; Gaussian width examples"],
      ["image transform 모음 (Rotation, Affine, scale, Flip, Erasing, Normalize)", "Image transform gallery (Rotation, Affine, scale, Flip, Erasing, Normalize)"],
      ["FMNIST CNN confusion matrix (칸을 누르면 수)", "FMNIST CNN confusion matrix (click a cell for its count)"]
    ],
    udemy: ""
  },
  {
    n: 12, file: "ch12-transfer-style", ready: true, adv: [5, 6, 7],
    name: { ko: "CNN - II", en: "CNN - II" },
    topic: { ko: "transfer learning과 style transfer", en: "Transfer learning and style transfer" },
    goal: { ko: "이미 학습된 network를 빌려 쓰는 방법과, feature의 통계(Gram matrix)로 그림 style을 옮기는 방법을 본다.", en: "Borrow networks that are already trained, and move a picture's style using feature statistics (the Gram matrix)." },
    sections: [
      ["transfer learning: 무엇을, 왜, 언제", "Transfer learning: what, why and when"],
      ["MNIST ↔ FMNIST: 작은 data로 transfer", "MNIST ↔ FMNIST: transfer with little data"],
      ["유명한 CNN 구조: AlexNet, VGG, ResNet", "Famous CNN architectures: AlexNet, VGG, ResNet"],
      ["ResNet-18, VGG-16으로 transfer (CIFAR10)", "Transfer with ResNet-18 and VGG-16 (CIFAR10)"],
      ["autoencoder로 pretraining", "Pretraining with autoencoders"],
      ["style transfer와 Gram matrix", "Style transfer and the Gram matrix"],
      ["style transfer algorithm", "The style transfer algorithm"],
      ["Colab 실습: 빌린 body와 residual connection", "Colab lab: a borrowed body and the residual connection"]
    ],
    figures: [
      ["얼마나 빌리나: ResNet-18 묶음 다섯 개 (data 양 × 비슷함)", "How much to borrow: ResNet-18 in five groups (data size × similarity)"],
      ["Layer별 freeze/unfreeze 스위치 그림 (MNIST ↔ FMNIST, 8가지 조합의 실제 accuracy)", "Layer-by-layer freeze/unfreeze switches (MNIST ↔ FMNIST, measured accuracy of 8 combinations)"],
      ["residual connection: 더하기 길이 있을 때 gradient (30 layer, slider)", "Residual connections: gradients with a shortcut (30 layers, slider)"],
      ["parameter는 어디에 있나: AlexNet, VGG-16, ResNet-18의 layer별 막대", "Where the parameters are: per-layer bars for AlexNet, VGG-16, ResNet-18"],
      ["CIFAR10 5,000장: 처음부터 vs ResNet-18·VGG-16 빌리기 막대", "CIFAR10 with 5,000 images: from scratch vs borrowed ResNet-18 and VGG-16 (bars)"],
      ["입력 크기와 feature map: 32 / 112 / 224 → ResNet-18 마지막 map", "Input size and feature maps: 32 / 112 / 224 → ResNet-18's last map"],
      ["autoencoder pretraining 결과 막대", "Autoencoder pretraining results (bars)"],
      ["작은 feature map으로 Gram matrix 계산하기 (칸 누르기, 자리 섞기)", "Computing a Gram matrix from small feature maps (click cells, shuffle positions)"],
      ["style transfer 결과 (무늬 2가지, β 3단계)와 반복에 따른 변화", "Style-transfer results (2 styles, 3 values of β) and the change over iterations"]
    ],
    udemy: ""
  },
  {
    n: 13, file: "ch13-rnn", ready: true, adv: [6],
    name: { ko: "RNN", en: "RNN" },
    topic: { ko: "sequence, GRU, LSTM", en: "Sequences, GRU, LSTM" },
    goal: { ko: "순서가 있는 data를 hidden state로 이어 가며 처리하는 방법(RNN, GRU, LSTM)과 그 한계를 본다. 14장 attention의 출발점.", en: "Process ordered data by carrying a hidden state (RNN, GRU, LSTM) and see its limits. The starting point for attention in chapter 14." },
    sections: [
      ["sequence data가 따로 필요한 이유", "Why sequences need their own models"],
      ["RNN의 작동: hidden state가 이어진다", "How RNNs work: the hidden state carries over"],
      ["PyTorch의 RNN class와 shape", "The RNN class in PyTorch and its shapes"],
      ["주기 3 무늬 예측, sine wave 이어 그리기", "Predicting a period-3 pattern; extrapolating a sine wave"],
      ["hidden state와 embedding", "Hidden states and embeddings"],
      ["GRU와 LSTM: gate로 기억 조절", "GRU and LSTM: gates that control memory"],
      ["RNN의 한계 → attention으로", "Limits of RNNs → on to attention"],
      ["Colab 실습: RNN을 code로", "Colab lab: the RNN in code"]
    ],
    figures: [
      ["순서 섞기: 값의 distribution은 같고 신호만 사라진다", "Shuffling: same value distribution, the signal is gone"],
      ["길이 바꾸기: 입력 칸이 정해진 FFN vs 같은 상자를 다시 쓰는 RNN (weight 수)", "Changing the length: an FFN with fixed input slots vs an RNN reusing one box (weight counts)"],
      ["펼친 RNN animation: time step마다 숫자 (입력을 눌러 바꾸기, w_x·w_h slider)", "Unrolled RNN animation with numbers at each time step (click inputs, w_x and w_h sliders)"],
      ["nn.RNN shape 그림: 축 이름이 붙은 입력, 출력, h_n (batch_first 스위치, parameter 수)", "nn.RNN shape picture: input, output, h_n with named axes (batch_first switch, parameter count)"],
      ["주기 3 무늬 한 칸씩: 앞 값만 보는 FFN vs h를 들고 가는 RNN", "Period-3 pattern step by step: an FFN seeing only the previous value vs an RNN carrying h"],
      ["sine wave 외삽: hidden 1·2·4·16 (t = 199부터, 앞·뒤 50칸 RMSE)", "Sine-wave extrapolation: hidden 1, 2, 4, 16 (from t = 199, RMSE of the first and last 50 steps)"],
      ["embedding = 표에서 행 꺼내기: 글자 → 번호 → E의 행", "Embedding = picking a row: character → number → row of E"],
      ["글자 embedding 2D 지도와 LSTM 글 만들기 (temperature slider)", "2-D map of character embeddings and LSTM text generation (temperature slider)"],
      ["LSTM gate slider: forget, input, output", "LSTM gate sliders: forget, input, output"],
      ["gradient를 거꾸로 따라가기: 칸마다 w_h(1 − h²)를 곱한다 (w_h slider)", "Walking the gradient back: multiply by w_h(1 − h²) at every step (w_h slider)"],
      ["PyTorch RNN: 거리별 gradient와 첫 값 기억하기 성공 수 (D 선택)", "PyTorch RNN: gradient by distance and recall successes (choose D)"],
      ["긴 sequence에서 gradient가 사라지는 그래프 (RNN, LSTM, forget bias 3; Advanced 상자)", "Gradients fading over a long sequence (RNN, LSTM, forget bias 3; Advanced box)"],
      ["첫 글자 기억하기 실험: 거리별 accuracy (RNN vs LSTM; Advanced 상자)", "Recall-the-first-bit experiment: accuracy by distance (RNN vs LSTM; Advanced box)"]
    ],
    udemy: ""
  },
  {
    n: 14, file: "ch14-transformer", ready: true, adv: [7],
    name: { ko: "Transformer", en: "Transformer" },
    topic: { ko: "attention, ViT, LLM", en: "Attention, ViT, LLMs" },
    goal: { ko: "query, key, value로 '어디를 볼지' 정하는 attention에서 시작해 Transformer block, ViT, LLM까지 shape와 함께 따라간다.", en: "Start from attention, where query, key and value decide where to look, and follow the Transformer block, ViT and LLMs with their shapes." },
    sections: [
      ["attention의 아이디어: 어디를 볼까", "The idea of attention: where to look"],
      ["query, key, value와 scaled dot-product attention", "Query, key, value and scaled dot-product attention"],
      ["self-attention과 multi-head attention", "Self-attention and multi-head attention"],
      ["positional encoding", "Positional encoding"],
      ["Transformer block: attention + FFN + residual + layer norm", "The Transformer block: attention + FFN + residual + layer norm"],
      ["encoder, decoder, masking", "Encoder, decoder and masking"],
      ["Vision Transformer (ViT): 사진을 patch로", "Vision Transformer (ViT): images as patches"],
      ["LLM: 다음 token 예측", "LLMs: predicting the next token"],
      ["Colab 실습: attention을 손으로, mask, 다음 글자 model", "Colab lab: attention by hand, the mask, a next-character model"]
    ],
    figures: [
      ["문장의 단어를 누르면 attention (GPT-2 small, layer·head slider)", "Click a word to see its attention (GPT-2 small, layer and head sliders)"],
      ["Q Kᵀ → softmax → × V를 행마다 한 단계씩 (row 고르기, Σ = 1 확인)", "Q Kᵀ → softmax → × V row by row, step by step (pick a row, check Σ = 1)"],
      ["query 하나를 움직여 보기", "Move one query"],
      ["왜 √d_k로 나누나", "Why divide by √d_k"],
      ["head 하나의 attention 표 (바로 앞, it, 첫 token head; layer의 head 12개 작은 그림)", "One head's attention table (previous-token, it, first-token heads; thumbnails of the layer's 12 heads)"],
      ["positional encoding 물결 그림과 자리 유사도 (sin 식 vs GPT-2 학습)", "Positional-encoding waves and position similarity (sinusoidal vs GPT-2 learned)"],
      ["원 위의 점으로 보는 PE(pos): 칸 한 쌍 = 각도 θ_i(pos)", "PE(pos) as points on circles: a slot pair = angle θ_i(pos)"],
      ["Transformer block 그림과 parameter 표", "Transformer block diagram and parameter table"],
      ["block 하나를 한 단계씩", "One block step by step"],
      ["causal mask 켜고 끄기", "Causal mask on and off"],
      ["ViT patch 나누기와 CLS attention", "ViT patch splitter and CLS attention"],
      ["GPT-2 token 나누기 (영어, 한국어)와 다음 token 확률 (temperature slider)", "GPT-2 tokenising (English, Korean) and next-token probabilities (temperature slider)"],
      ["문장 하나 = 다음 token 문제 여러 개", "One sentence = many next-token problems"]
    ],
    udemy: ""
  },
  {
    n: 15, file: "ch15-gan-diffusion", ready: true, adv: [5],
    name: { ko: "GAN·Diffusion", en: "GAN & Diffusion" },
    topic: { ko: "생성 model", en: "Generative models" },
    goal: { ko: "data의 distribution에서 새 sample을 뽑는 두 방법: 경쟁으로 배우는 GAN과, noise를 더했다가 되돌리는 diffusion. 마지막으로 AI 윤리와 앞으로 공부하는 법.", en: "Two ways to draw new samples from a data distribution: GANs, which learn through competition, and diffusion, which adds noise and learns to undo it. Then AI ethics and how to keep learning." },
    sections: [
      ["생성 model이란: distribution에서 뽑기", "What generative models do: sampling from a distribution"],
      ["GAN: generator와 discriminator의 게임", "GANs: the generator–discriminator game"],
      ["linear GAN과 CNN GAN (MNIST, FMNIST, CIFAR)", "Linear and CNN GANs (MNIST, FMNIST, CIFAR)"],
      ["diffusion의 아이디어: noise를 더하고 되돌리기", "The idea of diffusion: add noise, then undo it"],
      ["forward process와 noise schedule", "The forward process and the noise schedule"],
      ["denoising network와 학습 (DDPM loss)", "The denoising network and its training (DDPM loss)"],
      ["sampling: noise에서 그림으로", "Sampling: from noise to an image"],
      ["condition, guidance, latent diffusion (Stable Diffusion)", "Conditioning, guidance and latent diffusion (Stable Diffusion)"],
      ["AI 윤리와 앞으로 공부하는 법 (논문 읽기)", "AI ethics and how to keep learning (reading papers)"],
      ["Colab 실습: 작은 GAN과 diffusion", "Colab lab: a small GAN and a small diffusion"]
    ],
    figures: [
      ["Distribution에서 뽑기: 키 distribution과 새로 뽑은 20명", "Sampling a distribution: a height distribution and 20 new draws"],
      ["2D GAN 게임: D 5걸음, G 1걸음", "The 2-D GAN game: 5 D steps, 1 G step"],
      ["1D GAN: generator distribution이 data distribution을 따라가는 animation (peak 하나·둘, D(x) 곡선)", "1D GAN: the generator's distribution chasing the data's, animated (one or two peaks, D(x) curve)"],
      ["linear·CNN GAN이 만든 그림: MNIST, FMNIST, CIFAR10, epoch별", "Pictures from linear and CNN GANs: MNIST, FMNIST, CIFAR10, by epoch"],
      ["CNN GAN 구조: G는 키우고 D는 줄인다", "CNN GAN structure: G enlarges, D shrinks"],
      ["noise slider: 진짜 숫자에 noise를 더하는 forward process", "Noise slider: the forward process adding noise to a real digit"],
      ["pixel 하나에 noise 섞기 (t slider, ε 다시 뽑기)", "Mixing noise into one pixel (t slider, draw another ε)"],
      ["2D 점 구름 diffusion: 퍼졌다가 되돌아오는 animation", "2D point-cloud diffusion: spreading out and coming back, animated"],
      ["noise schedule 그래프 (β_t, ᾱ_t, √ᾱ_t, √(1−ᾱ_t))", "Noise-schedule plots (β_t, ᾱ_t, √ᾱ_t, √(1−ᾱ_t))"],
      ["x_t를 보고 ε 맞히기 = regression (pixel 하나짜리 그림)", "Guessing ε from x_t = a regression (one-pixel pictures)"],
      ["U-Net 구조 그림", "U-Net structure diagram"],
      ["pixel 하나짜리 sampling의 길", "Sampling paths for one-pixel pictures"],
      ["DDPM sampling: noise에서 숫자까지 중간 모습", "DDPM sampling: snapshots from noise to digits"],
      ["classifier-free guidance w = 0, 1, 3으로 만든 숫자 0~9", "Digits 0–9 made with classifier-free guidance w = 0, 1, 3"],
      ["작은 예에서 guidance w", "Guidance w on a toy example"]
    ],
    udemy: ""
  },
  {
    n: 16, label: "A", file: "appendix-ml-map", ready: true, adv: [5], appendix: true,
    name: { ko: "ML 지도", en: "ML map" },
    topic: { ko: "Deep learning 밖의 machine learning 키워드", en: "Machine-learning keywords outside deep learning" },
    goal: { ko: "machine learning 전체 지도(classic ML, tree와 ensemble, clustering, 압축과 이상 탐지, reinforcement learning, genetic algorithm)에서 본문에 없는 키워드를 한 줄 뜻, 핵심 식, 숫자 예제, 직접 학습해 보는 그림으로 정리한다.", en: "From the whole machine-learning map (classic ML, trees and ensembles, clustering, compression and anomaly detection, reinforcement learning, genetic algorithms), summarise the keywords the chapters do not cover, each with a one-line meaning, a key formula, a numeric example and a figure that trains live." },
    sections: [
      ["Classic ML: SVM, k-NN, Naive Bayes, logistic regression", "Classic ML: SVM, k-NN, Naive Bayes, logistic regression"],
      ["Trees & Ensembles: decision tree, random forest, AdaBoost, gradient boosting, XGBoost", "Trees & Ensembles: decision tree, random forest, AdaBoost, gradient boosting, XGBoost"],
      ["Clustering: k-means, k-means++, hierarchical, DBSCAN", "Clustering: k-means, k-means++, hierarchical, DBSCAN"],
      ["Compress & Detect: PCA, t-SNE, isolation forest", "Compress & Detect: PCA, t-SNE, isolation forest"],
      ["Reinforcement learning: MDP, Q-learning, SARSA, DQN, policy gradient, actor-critic", "Reinforcement learning: MDP, Q-learning, SARSA, DQN, policy gradient, actor-critic"],
      ["Genetic algorithm: selection, crossover, mutation", "Genetic algorithm: selection, crossover, mutation"],
      ["Colab 실습: classifier 다섯 개, k-means·PCA, genetic algorithm", "Colab lab: five classifiers, k-means and PCA, a genetic algorithm"],
      ["한 장 정리와 약자 사전", "One-page summary and dictionary"]
    ],
    figures: [
      ["mail 1000통으로 세는 Bayes 규칙 (P(spam), P(free | class) slider)", "Bayes' rule counted with 1000 mails (P(spam), P(free | class) sliders)"],
      ["같은 data에 logistic regression, k-NN, SVM, Naive Bayes의 경계", "Boundaries of logistic regression, k-NN, SVM and Naive Bayes on the same data"],
      ["질문 하나 고르기: 자르는 자리마다 Gini 감소", "Choosing one question: the Gini drop of each cut"],
      ["decision tree 깊이와 random forest tree 수", "Decision-tree depth and the number of random-forest trees"],
      ["gradient boosting: round마다 stump를 더하는 model과 MSE", "Gradient boosting: the model after each added stump, and its MSE"],
      ["k-means, k-means++ 한 step씩, DBSCAN의 ε", "k-means and k-means++ step by step, DBSCAN's ε"],
      ["hierarchical clustering의 dendrogram과 자르는 높이", "Hierarchical clustering: the dendrogram and the cut height"],
      ["PCA: 방향을 돌리며 남은 variance", "PCA: variance kept as the direction turns"],
      ["10차원 data의 PCA와 t-SNE", "PCA and t-SNE of 10-D data"],
      ["isolation forest: 고른 점을 혼자 남기는 무작위 자르기", "Isolation forest: random cuts that isolate a chosen point"],
      ["절벽 걷기: Q-learning과 SARSA의 경로와 보상", "Cliff walking: paths and returns of Q-learning and SARSA"],
      ["팔 3개 bandit의 policy gradient, critic 기준선 있음·없음", "Policy gradient on a 3-armed bandit, with and without a critic baseline"],
      ["OneMax 한 걸음씩: roulette, crossover, mutation", "OneMax step by step: roulette, crossover, mutation"],
      ["Peak 셋인 지형의 genetic algorithm", "A genetic algorithm on a three-peak landscape"]
    ],
    udemy: "",
    note: { ko: "machine learning 전체 지도에서 본문에 없는 키워드를 모은 부록.", en: "An appendix collecting the keywords of the whole machine-learning map that the chapters do not cover." }
  }
];

if (typeof module !== "undefined") module.exports = { DLEDU_PLAN, DLEDU_STAGES };
