# Alt-Mercury (仮) — Diffusion LLMの代替設計案

本ドキュメントは、公開情報のみを根拠に「Mercury 風の拡散型LLM」の代替案を設計したものです。実装可能性と説明責任を重視し、推定・補完部分は明示しています。

## 目的

- Inception Mercury の公開情報を踏まえ、近い振る舞いを持つ拡散型LLMの代替設計を提示する。
- 既存のLLM運用基盤（OpenAI互換APIなど）に差し替え可能な形での実装方針を示す。

## 公開情報から確認できる要点（要約）

- Mercury は拡散モデルに基づくLLMで、Transformerを用い、複数トークンを並列に生成する。  
- 学習は大規模（トリリオントークン級）、H100クラスのGPUを使用。  
- 生成は coarse-to-fine な並列更新で、推論エンジンは動的バッチやカスタムカーネルを活用。  
- OpenAI互換APIで提供され、プロンプト条件付けやストリーミングをサポート。  

出典: arXiv論文、Inception公式サイト、Inception APIドキュメント  
（末尾「参考リンク」参照）

## 代替設計の前提（補完・推定）

公開情報には「離散トークンでの拡散過程の具体実装」が明示されていないため、以下を採用します。

- **離散拡散（D3PM/Mask-and-Predict系）**を採用。  
  トークン列を[mask]へ確率的に置換する前向き過程を設計し、逆過程で原トークンを復元する。
- **双方向Transformer**（全トークン参照）を使用。  
  逆過程は全位置を同時に予測するため、因果マスクは不要。
- **coarse-to-fine**の実装として、各ステップで「高信頼トークンを凍結」し、未確定のみ再サンプリング。

## モデル設計

### アーキテクチャ

- ベース: Transformer（デコーダ風の全結合Self-Attention）
- 位置埋め込み: RoPEまたはALiBi
- 語彙: BPE/Unigram（既存コードLLM互換）
- 出力: 各位置のトークン分布を並列予測

### 条件付け（プロンプト対応）

プロンプト部分は固定トークンとして入力し、生成対象領域のみ拡散・更新する。

- 例: `prefix + [mask]*N` に対して逆拡散を実行  
- FIM（Fill-in-the-Middle）の場合は `prefix + [mask]*N + suffix` を用いる

## 学習設計

### 前向き過程（離散拡散）

各時刻 t でトークンを[mask]へ置換する確率を増やすノイズスケジュールを用いる。

- スケジュール: `q(z_t | z_{t-1})` は mask 置換率を増加
- 終端分布: ほぼ全トークンが[mask]の状態

### 逆過程（デノイザ学習）

1. 時刻 t をランダムサンプリング  
2. 元データ `x` を前向き過程で `z_t` に腐食  
3. モデル `p_theta(x | z_t)` を最大化（クロスエントロピー）

損失は論文に記載されている重み付き期待値（`gamma(t)`）に準拠。

### データ

- ウェブコーパス + コードコーパス
- 合成データ（自動生成のテストケース等）
- FIM/編集データを高比率で混入

## 学習設計（詳細）

### データ混合の考え方（推定）

- **コード中心**: コード 60-80%、自然言語 20-40%  
- **FIM/編集比率**: コード領域の 30-50% を FIM/編集に変換  
- **合成データ**: 10-30% をテスト生成や修正タスクで補強  

目的は「補完・編集の安定性」と「長文整合性」の両立。

### 前向き過程の具体化

- トークン置換は `[mask]` への単純置換を基本とし、  
  ステップ t でのマスク率 `m(t)` をスケジュールで制御。  
- 例（線形）: `m(t) = m_min + (m_max - m_min) * t / T`  
- 例（余弦）: `m(t) = m_min + (m_max - m_min) * (1 - cos(pi * t / T)) / 2`

### 逆過程の目的関数

- 基本はトークン単位のクロスエントロピー。  
- `gamma(t)` は「中盤を厚めに」し、  
  低ノイズ/高ノイズの極端領域を過学習しないよう抑制。  
- 例: `gamma(t) = 1 - cos(pi * t / T)` など。

### マスキング戦略

- **一様マスク**: 位置ごとに独立。シンプルで安定。  
- **スパンマスク**: 連続領域をまとめてマスク。FIMに強い。  
- **構文マスク**: 関数単位やブロック単位でマスク。編集に強い。  

初期は一様、安定後にスパン/構文を混ぜるのが現実的。

### 学習カリキュラム

- **Phase A**: 低ノイズ中心で安定学習  
- **Phase B**: 全スケジュールへ拡大  
- **Phase C**: FIM/編集比率を増やし実用指向へ寄せる  

### バッチ設計

- sequence length を混在させる (8K/32K/128K を混ぜる)  
- 長文は高コストなので 10-20% 程度に抑える  

### 最適化の目安（推定）

- optimizer: AdamW  
- lr: 1e-4 からウォームアップ後に cosine decay  
- weight decay: 0.1 前後  
- 混合精度 + 勾配クリップ  

### 学習時の評価

- 小規模固定ベンチ（mini HumanEval/MBPP）で継続追跡  
- FIM補完の "破綻率" を継続監視  
- 速度は学習後半に評価で十分  

### 失敗モードと対処

- **短文は良いが長文が崩れる**: 長文比率を段階的に増やす  
- **編集タスクが不安定**: 構文マスク比率を増やす  
- **反復で同一出力に収束**: 温度や信頼度閾値を再調整  

## ハイパーパラメータ表（モデルサイズ別・推定）

| モデル | パラメータ規模 | 隠れ次元 | 層数 | 注意ヘッド | コンテキスト | lr | batch tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mini | 1-3B | 2048-2560 | 24-28 | 16-20 | 32K | 1e-4 | 2-4M |
| Small | 5-8B | 3072-4096 | 32-40 | 24-32 | 64K | 8e-5 | 4-8M |
| Medium | 12-20B | 5120 | 48-56 | 40 | 128K | 6e-5 | 8-16M |

備考: batch tokens は総トークン/stepの目安。実際はGPU数と長文比率で調整。

## 学習パイプライン（実装図）

```
Raw Data
  ├─ Web + Code
  ├─ Synthetic (tests, fixes)
  └─ Private (optional)
        │
        ▼
Preprocess
  ├─ Normalize
  ├─ Dedup
  ├─ Tokenize
  └─ Shard
        │
        ▼
Dataset Mix
  ├─ Code (60-80%)
  ├─ NL (20-40%)
  └─ FIM/Edit (30-50% of code)
        │
        ▼
Forward Process
  ├─ Mask Schedule (linear/cosine)
  └─ z_t generation
        │
        ▼
Model Training
  ├─ Bidirectional Transformer
  ├─ Loss (gamma(t))
  └─ Mixed Precision
        │
        ▼
Eval Loop
  ├─ mini HumanEval/MBPP
  ├─ FIM failure rate
  └─ Overfit checks
        │
        ▼
Checkpoint + Analysis
```

## 推論設計

### 生成アルゴリズム（coarse-to-fine）

1. 生成領域をすべて[mask]で初期化  
2. 各ステップで全位置を並列予測  
3. 高信頼トークンを凍結し、残りのみ[mask]として次ステップへ  
4. 既定のステップ数（例: 8〜16）で完了

信頼度は最大確率、あるいはエントロピーで判定。

### ストリーミング（Diffusing表示）

中間ステップの生成文を逐次返すことで、拡散の「収束過程」を可視化。

## ノイズスケジュールと更新戦略（詳細）

### ノイズスケジュール案

- **線形マスク率**: t に比例して mask 率を増やす。実装が簡単で安定。  
- **余弦スケジュール**: 序盤は緩やか、終盤で急激にマスク率を上げる。高品質寄り。  
- **指数スケジュール**: 早期に強く壊す。高速だが品質が落ちやすい。  

現実的には、品質優先なら「余弦」、速度優先なら「線形」が妥当。

### 比較表（ノイズスケジュール）

| 方式 | メリット | デメリット | 推奨用途 |
| --- | --- | --- | --- |
| 線形 | 実装が簡単、挙動が安定 | 高品質領域で頭打ちになりやすい | MVP、速度優先 |
| 余弦 | 品質が出やすい | 収束が遅め、調整が必要 | 品質優先、最終版 |
| 指数 | 早期に強く壊せる | 品質劣化しやすい | 高速実験、探索 |

### 更新戦略案

- **固定ステップ**: 8〜16ステップで一定。APIの遅延が読みやすい。  
- **信頼度閾値**: トークンの最大確率 or 低エントロピーで固定。  
- **動的停止**: 全体の平均エントロピーが閾値以下で停止。  

### 追加の工夫（推定）

- **階層的更新**: 文章構造の高レベル（構文/関数境界）から固定し、細部を後で詰める。  
- **温度アニーリング**: 序盤は高温で探索、終盤は低温で収束。  
- **FIM最適化**: prefix/suffix間の整合性を重視し、境界近傍のトークンを優先更新。  

### 比較表（更新戦略）

| 方式 | メリット | デメリット | 推奨用途 |
| --- | --- | --- | --- |
| 固定ステップ | レイテンシが読みやすい | 品質調整が粗い | プロダクション初期 |
| 信頼度閾値 | 自然に品質へ寄る | レイテンシが揺れる | 品質重視 |
| 動的停止 | 最短で収束する | 実装複雑、ばらつき | 高速化チューニング |

## サービング設計

- OpenAI互換API（`/v1/chat/completions` など）  
- 動的バッチング + ページング  
- カスタムカーネル（全トークン並列予測に最適化）
- 既定の最大生成長: 8K〜16K（公開API仕様に整合）

## 評価・品質指標

- Code: HumanEval, MBPP, EvalPlus, MultiPL-E, LiveCodeBench など  
- 速度: tokens/sec を主指標にし、ARモデルと比較  
- 実運用: 補完/編集（FIM, Next Edit, Apply Edit）を重点評価

## リスクと注意点

- 並列生成は**局所的整合性**が弱くなりやすい  
- ステップ数削減は品質劣化とトレードオフ  
- 編集系タスクはデータ分布が品質に直結する

## 実装の最小スコープ（MVP）

1. 8〜16ステップのMask-and-Predict拡散  
2. FIMデータを含むコード特化モデル  
3. OpenAI互換API + diffusingストリーミング  

## 実装ロードマップ（タスク分解）

### フェーズ1: コア学習

- データ整備: コード中心のコーパス + FIMデータ生成  
- 前向き過程: mask 率スケジュールと forward_mask 実装  
- 逆過程: 双方向Transformerの学習 + gamma(t) 重み付け  

### スプリント内訳（例: 2週間単位）

#### Sprint 1: データと前処理

- データ収集パイプライン（コード + テキスト）  
- FIMサンプル生成（prefix/middle/suffix）  
- トークナイザ固定（BPE/Unigram）  
- データスキーマとシャーディング  

**DoD（完了条件）**

- 5TB相当のシャード生成が自動化され、再現性のあるバージョン管理ができる  
- FIM比率/分布が可視化され、再現可能なサンプル抽出ができる  
- トークナイザと語彙が固定され、推論時互換性が担保できる  

#### Sprint 2: 拡散前向き過程

- maskスケジュール（線形/余弦）  
- forward_mask 実装とテスト  
- データローダ統合  

**DoD（完了条件）**

- forward_mask の実装がユニットテストで検証済み  
- 線形/余弦の両スケジュールで学習が立ち上がる  

#### Sprint 3: 逆過程モデル

- 双方向Transformerのベース構築  
- loss計算（gamma(t) 重み）  
- 学習ループ（分散/混合精度）  

**DoD（完了条件）**

- 1B級の試験モデルが安定収束する  
- loss曲線が一貫して低下し、オーバーフィット兆候を監視可能  

#### Sprint 4: 推論ループ

- coarse-to-fine 推論実装  
- 信頼度計算（max prob / entropy）  
- ステップ数比較（8/12/16）  

**DoD（完了条件）**

- 8/12/16ステップの速度・品質が比較可能  
- 主要ケース（補完/編集）で破綻が無い  

#### Sprint 5: サービング

- OpenAI互換API  
- ストリーミング + diffusing表示  
- 動的バッチングの雛形  

**DoD（完了条件）**

- 互換APIでの基本動作（chat/FIM）が通る  
- ストリーミングで中間状態が表示できる  

#### Sprint 6: 評価とチューニング

- コードベンチ評価  
- 品質-速度の比較  
- FIM/編集性能の重点改善  

**DoD（完了条件）**

- HumanEval/MBPP/EvalPlusで基準値を超える  
- 品質-速度フロンティアの可視化が完了  

### リソース見積もり（概算）

- **学習**: H100 80GB x 64〜256基で 2〜6 週間  
- **試験モデル**: H100 80GB x 8〜32基で 1〜2 週間  
- **推論検証**: H100 80GB x 4〜8基で 1 週間  
- **人員**: 研究2〜4名 + システム2〜3名 + データ1〜2名  
- **総期間**: MVPまで 8〜12 週間

## 成果物テンプレ（評価・ベンチ）

### 評価レポート（例）

```
# Alt-Mercury 評価レポート

## 概要
- 対象モデル: alt-mercury-coder-mini
- 学習ステップ: 250k
- 推論設定: 12 steps, temperature 0.7

## ベンチ結果
| Benchmark | Pass@1 | Notes |
| --- | --- | --- |
| HumanEval |  |  |
| MBPP |  |  |
| EvalPlus |  |  |
| MultiPL-E |  |  |

## 速度
- Tokens/sec (H100): 
- レイテンシ（P50/P95）:

## 所見
- 
```

### ベンチ比較表（例）

| Model | Steps | HumanEval | MBPP | EvalPlus | MultiPL-E | Tokens/sec |
| --- | --- | --- | --- | --- | --- | --- |
| alt-mercury-mini | 8 |  |  |  |  |  |
| alt-mercury-mini | 12 |  |  |  |  |  |
| alt-mercury-mini | 16 |  |  |  |  |  |
| Baseline AR | n/a |  |  |  |  |  |

## 技術的リスクと対策

### 品質

- **並列生成による一貫性崩れ**  
  対策: 低温アニーリング、境界優先更新、FIMデータ比率強化  
- **長文整合性の低下**  
  対策: ステップ数の動的増加、段階的固定を導入  

### 速度

- **ステップ数増による遅延**  
  対策: 動的停止/信頼度閾値の導入、部分更新  
- **動的バッチングの不安定さ**  
  対策: レイテンシ優先/スループット優先の切替  

### 運用

- **API互換性の差異**  
  対策: OpenAI互換スキーマの継続テスト  
- **ストリーミングの可視化負荷**  
  対策: diffusingはオプション化、間引き表示  

## 評価スコア目標（最低ライン/目標ライン）

### コードベンチ（Pass@1）

| Benchmark | 最低ライン | 目標ライン |
| --- | --- | --- |
| HumanEval | 70 | 80 |
| MBPP | 60 | 70 |
| EvalPlus | 65 | 75 |
| MultiPL-E | 55 | 65 |

### 実運用指標

- **補完品質（開発者評価）**: 平均4.0/5以上  
- **編集成功率（Apply/Next Edit）**: 70%（最低）/ 80%（目標）  

## プロジェクトKPI

### 速度

- **Tokens/sec (H100)**: 500+（最低）/ 800+（目標）  
- **P95 レイテンシ**: 500ms以内（補完モード）  

### 品質

- **HumanEval Pass@1**: 70+（最低）/ 80+（目標）  
- **FIM成功率**: 70%（最低）/ 80%（目標）  

### コスト

- **推論コスト**: ARモデル比 0.5x 以下（最低）/ 0.3x 以下（目標）  

### 運用

- **API互換性**: 主要パラメータ 100% 対応  
- **稼働率**: 99.5%（最低）/ 99.9%（目標）  
### フェーズ2: 推論最適化

- coarse-to-fine推論ループの実装  
- 信頼度 기반の凍結戦略（max prob / entropy）  
- ステップ数のチューニング（8/12/16の比較）  

### フェーズ3: サービング

- OpenAI互換API (chat + FIM)  
- ストリーミング + diffusing表示  
- 動的バッチングとレイテンシ計測  

### フェーズ4: 評価

- コードベンチ（HumanEval/MBPP/EvalPlus等）  
- 実運用指標（補完/編集の体感レイテンシ）  
- 品質-速度のフロンティア可視化  

## 擬似コード

```python
# Training (single step)
x = sample_data()
t = sample_time()
z_t = forward_mask(x, t)
logits = model(z_t)
loss = cross_entropy(logits, x, weight=gamma(t))

# Inference
z = mask_all(target_len)
for t in schedule:
    logits = model(z)
    tokens, confidence = decode(logits)
    z = freeze_high_confidence(tokens, confidence, z)
return z
```

## 推論アルゴリズム詳細（擬似コードと例）

### 擬似コード（coarse-to-fine）

```python
def diffuse_generate(prompt_tokens, target_len, steps=12, temp_start=1.0, temp_end=0.6):
    # 1) 初期化: 生成領域は全mask
    z = prompt_tokens + [MASK] * target_len

    for i in range(steps):
        t = steps - i
        temperature = temp_end + (temp_start - temp_end) * (t / steps)

        # 2) 全位置の並列予測
        logits = model(z)
        probs = softmax(logits / temperature)

        # 3) トークンをサンプルし、信頼度を評価
        tokens = sample_all_positions(probs)
        conf = max_prob(probs)

        # 4) 高信頼を凍結、低信頼をmaskに戻す
        z = freeze_or_mask(z, tokens, conf, threshold=conf_schedule(i))

    return z
```

### 例（FIM）

```
Input:
  prefix: "def add(a, b):\n"
  suffix: "\nprint(add(2, 3))"
  target_len: 16

Init:
  "def add(a, b):\n" + [MASK]*16 + "\nprint(add(2, 3))"

Step 1..N:
  逐次 refine して "    return a + b" などを形成
```

### conf_schedule の例

- 早期は低め（探索重視）、後半で高め（収束重視）  
- 例: `threshold = 0.2 + 0.6 * (i / steps)`  

## モデルカード草案（簡易）

### モデル名

Alt-Mercury Coder (仮)

### 目的

高速なコード補完・編集・FIMに特化した拡散型LLM。

### 想定用途

- コード補完、FIM、Apply Edit、Next Edit
- ドキュメント生成、簡易な説明文生成

### 非推奨用途

- 重要な法務/医療判断
- 長文の厳密推論（誤りが混入しやすい）

### 制限

- 並列生成ゆえに長距離整合性が弱くなることがある  
- FIMや編集はデータ分布に強く依存  

### 安全性/バイアス

- 学習データ由来のバイアスを含む可能性  
- 生成物の検証を推奨  

## API仕様（実装向け）

### エンドポイント（OpenAI互換）

- `POST /v1/chat/completions`
- `POST /v1/fim/completions` (FIM専用)
- `POST /v1/edit/completions` (Next Edit)
- `POST /v1/apply/completions` (Apply Edit)

### 入力（例: Chat）

```json
{
  "model": "alt-mercury-coder",
  "messages": [
    {"role": "system", "content": "You are a helpful coding assistant."},
    {"role": "user", "content": "Write a Python function to add two numbers."}
  ],
  "max_tokens": 512,
  "temperature": 0.7,
  "steps": 12,
  "diffuse_stream": true
}
```

### 出力（例: Chat）

```json
{
  "id": "cmpl-123",
  "object": "chat.completion",
  "choices": [
    {"index": 0, "message": {"role": "assistant", "content": "def add(a, b): return a + b"}}
  ],
  "usage": {"prompt_tokens": 18, "completion_tokens": 12, "total_tokens": 30}
}
```

### ストリーミング（diffusing表示）

- `diffuse_stream: true` の場合、各ステップの中間結果を逐次送出  
- `data: {choices:[{delta:{content:"..."}}]}` の形式で更新  

### パラメータ

- `steps`: 拡散ステップ数 (例: 8/12/16)  
- `temperature`: サンプリング温度  
- `conf_threshold`: 凍結閾値（省略時は schedule 使用）  
- `diffuse_stream`: 中間ステップ出力の有効化  

## サービング実装詳細（概要）

### バッチング

- 動的バッチングで同一steps/temperatureのリクエストを束ねる  
- P95レイテンシを守るため最大待機時間を設定  

### キャッシュ

- プロンプト埋め込みをキャッシュ  
- FIMは prefix/suffix のキャッシュ再利用  

### 制御パラメータ

- `steps` を品質/速度のトレードオフとして外部から指定可能  
- `conf_threshold` で収束判定を調整  

### 安全運用

- 長時間リクエストは中断/スロットリング  
- モデル更新時にA/Bテストで回帰防止  

## 参考リンク（公開情報）

- Mercury: Ultra-Fast Language Models Based on Diffusion (arXiv)  
  https://arxiv.org/abs/2506.17298
- Inception Labs 公式サイト  
  https://www.inceptionlabs.ai/
- Inception API Docs (Models / Streaming & Diffusion)  
  https://docs.inceptionlabs.ai/get-started/models  
  https://docs.inceptionlabs.ai/capabilities/streaming
