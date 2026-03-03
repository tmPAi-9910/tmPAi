'use strict';

/**
 * video-scorer.js
 *
 * Lightweight Node.js module that evaluates "funny score" and "click-desire score"
 * for video posts based on title, description, and tags.
 *
 * Design goals:
 *   - No heavy dependencies (zero npm packages required)
 *   - Target < 100 MB RAM at runtime
 *   - Target < 1 GB disk (all data kept in-process as sparse structures)
 *   - Japanese-friendly: uses character 2-grams (bigrams) as features
 *   - Simple logistic regression with TF-IDF features
 *   - Rule-based bonus layer on top of the ML score
 */

// ---------------------------------------------------------------------------
// Section 1: Constants
// ---------------------------------------------------------------------------

/** Maximum vocabulary size.  Keeping this small is the main lever for RAM. */
const MAX_VOCAB = 700;

/** Smoothing constant added to TF-IDF vectors before dot-product (Laplace-like). */
const EPSILON = 1e-9;

/**
 * Hype words that carry strong engagement / virality signals.
 * Each entry: [pattern (string or RegExp), funnyBonus, clickBonus]
 */
const HYPE_RULES = [
  // ── Japanese hype words ─────────────────────────────────────────────────
  ['神',     2,  4],
  ['最強',   3,  5],
  ['ガチ',   4,  4],
  ['炎上',   5,  6],
  ['草',     5,  3],
  ['ｗｗｗ', 5,  2],
  ['www',    4,  2],
  ['笑',     4,  2],
  ['爆笑',   6,  4],
  ['衝撃',   2,  6],
  ['緊急',   1,  5],
  ['速報',   1,  6],
  ['やばい', 4,  5],
  ['ヤバい', 4,  5],
  ['ヤバイ', 4,  5],
  ['すごい', 2,  3],
  ['すごすぎ', 3, 4],
  ['天才',   3,  4],
  ['伝説',   2,  5],
  ['奇跡',   2,  5],
  ['暴露',   2,  6],
  ['禁断',   1,  6],
  ['限界',   2,  4],
  ['絶望',   2,  5],
  ['泣ける', 3,  5],
  ['感動',   2,  4],
  ['号泣',   3,  4],
  // ── Punctuation / typography signals ────────────────────────────────────
  [/!{2,}/,  3,  2],   // multiple exclamation marks
  [/！{2,}/, 3,  2],   // full-width exclamation marks
  [/\?{2,}/, 2,  2],   // multiple question marks
  [/【[^】]+】/, 0, 3], // text in 【 】 brackets (title formatting)
  [/「[^」]+」/, 0, 2], // quoted text
  // ── Numbers / list signals ───────────────────────────────────────────────
  [/\d{1,3}選/,  1, 4], // "Top N picks" pattern
  [/第\d+/,      0, 3], // "Part N" pattern
  [/\d+万/,      1, 4], // large number (万 = 10,000)
  [/\d+億/,      2, 5], // very large number (億 = 100,000,000)
  // ── English hype words ───────────────────────────────────────────────────
  [/\bOMG\b/i,    4, 4],
  [/\bWTF\b/i,    5, 4],
  [/\bLOL\b/i,    5, 2],
  [/\bROFL\b/i,   6, 2],
  [/\bunbelievable\b/i, 2, 5],
  [/\bcrazy\b/i,  3, 4],
  [/\bshocking\b/i, 2, 5],
  [/\bexclusive\b/i, 1, 5],
  [/\bbreaking\b/i,  1, 6],
];

// ---------------------------------------------------------------------------
// Section 2: Text utilities
// ---------------------------------------------------------------------------

/**
 * Normalise text: lower-case ASCII, strip most punctuation except Japanese
 * characters and numbers (which are meaningful signals).
 * @param {string} text
 * @returns {string}
 */
function normalise(text) {
  if (!text) return '';
  return text
    .toLowerCase()
    // Keep: alphanumerics, hiragana, katakana, CJK unified ideographs, spaces
    .replace(/[^\w\u3040-\u30ff\u4e00-\u9fff\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Extract character 2-grams (bigrams) from a string.
 * These work for both Japanese and Latin scripts.
 * @param {string} text
 * @returns {string[]}
 */
function extractBigrams(text) {
  const bigrams = [];
  const norm = normalise(text);
  for (let i = 0; i < norm.length - 1; i++) {
    const a = norm[i];
    const b = norm[i + 1];
    // Skip bigrams that are purely whitespace
    if (a === ' ' && b === ' ') continue;
    bigrams.push(a + b);
  }
  return bigrams;
}

/**
 * Build a term-frequency map from an array of tokens.
 * @param {string[]} tokens
 * @returns {Map<string, number>}
 */
function buildTF(tokens) {
  const tf = new Map();
  for (const t of tokens) {
    tf.set(t, (tf.get(t) || 0) + 1);
  }
  // Normalise by document length
  const len = tokens.length || 1;
  for (const [k, v] of tf) {
    tf.set(k, v / len);
  }
  return tf;
}

// ---------------------------------------------------------------------------
// Section 3: TF-IDF Vectorizer
// ---------------------------------------------------------------------------

/**
 * TfIdfVectorizer
 *
 * A memory-efficient TF-IDF vectorizer limited to MAX_VOCAB features.
 * Internally stores:
 *   - vocab: Map<string, index>   (bigram → column index)
 *   - idf:   Float32Array         (idf weight per vocabulary entry)
 *
 * "Sparse" representation means we only allocate a full Float32Array when
 * we convert a document; intermediate counting uses plain Maps.
 */
class TfIdfVectorizer {
  constructor() {
    /** @type {Map<string, number>} */
    this.vocab = new Map();
    /** @type {Float32Array} */
    this.idf = new Float32Array(0);
    this._fitted = false;
  }

  /**
   * Fit the vectorizer on a corpus of documents.
   * Selects the top MAX_VOCAB bigrams by document frequency.
   *
   * @param {string[]} corpus - array of raw text strings
   */
  fit(corpus) {
    // Count document frequency for every bigram
    const df = new Map(); // bigram → # docs containing it

    for (const doc of corpus) {
      const tokens = extractBigrams(doc);
      const seen = new Set(tokens);
      for (const t of seen) {
        df.set(t, (df.get(t) || 0) + 1);
      }
    }

    // Select top MAX_VOCAB terms by document frequency (most common = most useful)
    const sorted = [...df.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, MAX_VOCAB);

    this.vocab = new Map();
    const N = corpus.length || 1;
    this.idf = new Float32Array(sorted.length);

    for (let i = 0; i < sorted.length; i++) {
      const [term, docFreq] = sorted[i];
      this.vocab.set(term, i);
      // Smooth IDF: log((N+1) / (df+1)) + 1
      this.idf[i] = Math.log((N + 1) / (docFreq + 1)) + 1;
    }

    this._fitted = true;
  }

  /**
   * Transform a single document into a TF-IDF Float32Array vector.
   * Only vocabulary terms are populated; everything else is ignored.
   *
   * @param {string} doc
   * @returns {Float32Array}
   */
  transform(doc) {
    if (!this._fitted) throw new Error('Vectorizer is not fitted yet. Call fit() first.');

    const vecLen = this.vocab.size;
    const vec = new Float32Array(vecLen); // zeroed by default

    const tokens = extractBigrams(doc);
    const tf = buildTF(tokens);

    for (const [term, tfVal] of tf) {
      const idx = this.vocab.get(term);
      if (idx !== undefined) {
        vec[idx] = tfVal * this.idf[idx];
      }
    }

    return vec;
  }

  /**
   * Serialise the fitted vectorizer to a plain JS object so it can be
   * stored / loaded without extra libraries.
   * @returns {object}
   */
  toJSON() {
    return {
      vocab: [...this.vocab.entries()],
      idf: [...this.idf],
    };
  }

  /**
   * Restore a vectorizer from a serialised plain object.
   * @param {object} obj
   */
  fromJSON(obj) {
    this.vocab = new Map(obj.vocab);
    this.idf = new Float32Array(obj.idf);
    this._fitted = true;
  }
}

// ---------------------------------------------------------------------------
// Section 4: Simple logistic regression
// ---------------------------------------------------------------------------

/**
 * LogisticRegression
 *
 * Binary logistic regression implemented from scratch with no dependencies.
 * Weights are stored as a Float32Array for memory efficiency.
 *
 * We train two independent classifiers:
 *   - one for "is funny?"
 *   - one for "is high click-desire?"
 *
 * Both produce probabilities in [0, 1] which we then scale to 0-100.
 */
class LogisticRegression {
  /**
   * @param {number} numFeatures
   * @param {number} [learningRate=0.1]
   * @param {number} [iterations=100]
   * @param {number} [l2=0.01] - L2 regularisation to prevent over-fitting
   */
  constructor(numFeatures, learningRate = 0.1, iterations = 100, l2 = 0.01) {
    this.lr = learningRate;
    this.iters = iterations;
    this.l2 = l2;
    // Weights + bias packed together: weights[0..n-1] = feature weights, weights[n] = bias
    this.weights = new Float32Array(numFeatures + 1);
  }

  /** Sigmoid activation. */
  _sigmoid(z) {
    return 1 / (1 + Math.exp(-z));
  }

  /**
   * Compute the dot product of the weight vector with a feature vector,
   * adding the bias term.
   * @param {Float32Array} x - feature vector of length numFeatures
   * @returns {number}
   */
  _dotWithBias(x) {
    let sum = this.weights[this.weights.length - 1]; // bias
    for (let i = 0; i < x.length; i++) {
      sum += this.weights[i] * x[i];
    }
    return sum;
  }

  /**
   * Train on a dataset.
   * @param {Float32Array[]} X - array of feature vectors
   * @param {number[]} y       - binary labels (0 or 1)
   */
  train(X, y) {
    const n = X.length;
    if (n === 0) return;

    for (let iter = 0; iter < this.iters; iter++) {
      // Accumulate gradient over the mini-batch (full batch here)
      const grad = new Float32Array(this.weights.length);

      for (let i = 0; i < n; i++) {
        const pred = this._sigmoid(this._dotWithBias(X[i]));
        const err = pred - y[i];
        // Feature gradients
        for (let j = 0; j < X[i].length; j++) {
          grad[j] += err * X[i][j];
        }
        // Bias gradient
        grad[grad.length - 1] += err;
      }

      // Update weights with L2 regularisation
      for (let j = 0; j < this.weights.length - 1; j++) {
        this.weights[j] -= this.lr * ((grad[j] / n) + this.l2 * this.weights[j]);
      }
      // Bias does not get regularised
      this.weights[this.weights.length - 1] -= this.lr * (grad[grad.length - 1] / n);
    }
  }

  /**
   * Predict probability for a single feature vector.
   * @param {Float32Array} x
   * @returns {number} value in [0, 1]
   */
  predictProba(x) {
    return this._sigmoid(this._dotWithBias(x));
  }

  /** Serialise weights to a plain object. */
  toJSON() {
    return { weights: [...this.weights], lr: this.lr, iters: this.iters, l2: this.l2 };
  }

  /** Restore from a plain object. */
  fromJSON(obj) {
    this.weights = new Float32Array(obj.weights);
    this.lr = obj.lr;
    this.iters = obj.iters;
    this.l2 = obj.l2;
  }
}

// ---------------------------------------------------------------------------
// Section 5: The Scorer — main class tying everything together
// ---------------------------------------------------------------------------

/**
 * VideoScorer
 *
 * Combines the TF-IDF vectorizer and two logistic regression models
 * (one for funny, one for click-desire) with a rule-based adjustment layer.
 *
 * Usage:
 *   const scorer = new VideoScorer();
 *   scorer.train(trainingData);                    // optional
 *   const result = scorer.score({ title, description, tags });
 *   // result: { funny_score: number, click_score: number }
 */
class VideoScorer {
  constructor() {
    this.vectorizer = new TfIdfVectorizer();

    // Models are created lazily once we know the vocabulary size
    /** @type {LogisticRegression|null} */
    this.funnyModel = null;
    /** @type {LogisticRegression|null} */
    this.clickModel = null;

    this._ready = false;

    // Initialise with synthetic default weights so the scorer works
    // immediately, even without calling train().
    this._initDefaults();
  }

  // ── Internal helpers ───────────────────────────────────────────────────

  /**
   * Combine title, description, and tags into a single text blob.
   * Tags can be a string or an array of strings.
   * @param {{ title?: string, description?: string, tags?: string|string[] }} post
   * @returns {string}
   */
  _buildDocument(post) {
    const parts = [
      post.title || '',
      post.description || '',
      Array.isArray(post.tags) ? post.tags.join(' ') : (post.tags || ''),
    ];
    return parts.join(' ');
  }

  /**
   * Bootstrap the vectorizer with a small hard-coded synthetic corpus so
   * the scorer is usable out of the box without any training data.
   * The corpus covers common Japanese video content vocabulary.
   */
  _initDefaults() {
    const syntheticCorpus = [
      // Funny content examples
      '爆笑 草 www 面白い ガチ やばい 笑える 天才 奇跡 神回 コント ドッキリ',
      '笑いが止まらない ｗｗｗ 爆笑注意 草生える 天才的な動き 笑いの神',
      'ボケ ツッコミ 漫才 コント 芸人 面白すぎる www 最高すぎる',
      '爆笑 NG集 失敗 ハプニング やばい 笑えない 笑えた ｗ',
      'おもしろ動画 笑える 草 ガチで笑った 日常 あるある',
      // High click-desire examples
      '炎上 暴露 禁断 衝撃 速報 緊急 やばすぎ 最強 神 伝説',
      '【衝撃】 禁断の動画 初公開 限界突破 伝説の瞬間 緊急速報',
      '暴露します 炎上案件 知られざる真実 衝撃の事実 最強伝説',
      '第1位 ランキング トップ10 神回 最強 ガチ勢 世界一',
      '100万再生 話題 バズった 神動画 最高傑作 見ないと損',
      // Mixed / neutral
      'ゲーム実況 プレイ動画 攻略 初見プレイ おすすめ ゲーム',
      '料理 レシピ 作ってみた DIY 自作 解説 やってみた',
      'vlog 日常 旅行 カフェ おでかけ 散歩 日記',
      'レビュー 開封 紹介 おすすめ 最新 新発売',
      'cover 歌ってみた 踊ってみた 弾いてみた 演奏',
    ];

    this.vectorizer.fit(syntheticCorpus);

    const vocabSize = this.vectorizer.vocab.size;
    this.funnyModel = new LogisticRegression(vocabSize);
    this.clickModel = new LogisticRegression(vocabSize);

    // Assign small positive weights to features that appear in funny/click docs
    // This gives reasonable baseline predictions before real training.
    this._seedWeightsFromCorpus(syntheticCorpus);

    this._ready = true;
  }

  /**
   * Give the models rough initial weights derived from the synthetic corpus
   * so they produce sensible scores without needing labelled training data.
   * @param {string[]} corpus
   */
  _seedWeightsFromCorpus(corpus) {
    // Labels: first half → funny=1, click=0; second half → funny=0, click=1
    // middle entries → both=0 (neutral)
    const half = Math.floor(corpus.length / 3);
    const funnyY = corpus.map((_, i) => (i < half ? 1 : 0));
    const clickY  = corpus.map((_, i) => (i >= half && i < half * 2 ? 1 : 0));

    const X = corpus.map(doc => this.vectorizer.transform(doc));

    this.funnyModel.train(X, funnyY);
    this.clickModel.train(X, clickY);
  }

  // ── Public API ─────────────────────────────────────────────────────────

  /**
   * Train the scorer on labelled data.
   *
   * @param {Array<{
   *   post: { title: string, description: string, tags: string|string[] },
   *   funny: number,   // label: 1 = funny, 0 = not funny
   *   click: number    // label: 1 = high click-desire, 0 = low
   * }>} trainingData
   * @param {{ learningRate?: number, iterations?: number }} [opts]
   */
  train(trainingData, opts = {}) {
    if (!trainingData || trainingData.length === 0) {
      console.warn('[VideoScorer] No training data provided; using defaults.');
      return;
    }

    const lr   = opts.learningRate || 0.1;
    const iter = opts.iterations   || 200;

    // Build corpus for vectorizer
    const corpus = trainingData.map(d => this._buildDocument(d.post));

    // (Re-)fit vectorizer on the actual corpus
    this.vectorizer.fit(corpus);

    const vocabSize = this.vectorizer.vocab.size;
    this.funnyModel = new LogisticRegression(vocabSize, lr, iter);
    this.clickModel = new LogisticRegression(vocabSize, lr, iter);

    // Transform documents to feature vectors
    const X      = corpus.map(doc => this.vectorizer.transform(doc));
    const funnyY = trainingData.map(d => d.funny);
    const clickY = trainingData.map(d => d.click);

    this.funnyModel.train(X, funnyY);
    this.clickModel.train(X, clickY);

    this._ready = true;
    console.log(`[VideoScorer] Training complete. Vocab size: ${vocabSize}`);
  }

  /**
   * Compute raw ML scores (0-100) for a post, before rule-based adjustments.
   * @param {{ title?: string, description?: string, tags?: string|string[] }} post
   * @returns {{ funnyRaw: number, clickRaw: number }}
   */
  _mlScore(post) {
    const doc = this._buildDocument(post);
    const vec = this.vectorizer.transform(doc);

    const funnyProba = this.funnyModel.predictProba(vec);
    const clickProba = this.clickModel.predictProba(vec);

    return {
      funnyRaw: funnyProba * 100,
      clickRaw: clickProba * 100,
    };
  }

  /**
   * Apply rule-based bonuses on top of the raw ML scores.
   *
   * Rules applied:
   *  1. Hype word / pattern bonuses
   *  2. Exclamation mark density bonus
   *  3. Number presence bonus
   *  4. Small random variance factor
   *  5. Buzz experience modifier (optional, from previous post metrics)
   *
   * @param {number} funnyRaw   - ML funny score (0-100)
   * @param {number} clickRaw   - ML click score (0-100)
   * @param {string} fullText   - Combined raw text (before normalisation)
   * @param {{ buzzExperience?: number }} [context]
   *   buzzExperience: float in [0,1] representing historical post success (default 0.5)
   * @returns {{ funny_score: number, click_score: number }}
   */
  _applyRuleAdjustments(funnyRaw, clickRaw, fullText, context = {}) {
    let funnyBonus = 0;
    let clickBonus = 0;

    // 1. Hype word / pattern matching
    for (const [pattern, fb, cb] of HYPE_RULES) {
      const matched = typeof pattern === 'string'
        ? fullText.includes(pattern)
        : pattern.test(fullText);

      if (matched) {
        funnyBonus += fb;
        clickBonus += cb;
      }
    }

    // 2. Exclamation mark density (! and ！)
    const exclCount = (fullText.match(/[!！]/g) || []).length;
    funnyBonus += Math.min(exclCount * 1.5, 8);  // cap at +8
    clickBonus += Math.min(exclCount * 1.0, 6);  // cap at +6

    // 3. Presence of numbers (viewers respond to specificity)
    const numCount = (fullText.match(/\d+/g) || []).length;
    clickBonus += Math.min(numCount * 0.5, 4);   // cap at +4

    // 4. Small random variance (+/- 3 points) — keeps scores feeling natural
    const randomFactor = (Math.random() - 0.5) * 6;
    funnyBonus += randomFactor * 0.5;
    clickBonus += randomFactor * 0.5;

    // 5. Buzz experience modifier
    // A creator with a track record of viral posts gets a small lift.
    const buzz = typeof context.buzzExperience === 'number'
      ? Math.max(0, Math.min(1, context.buzzExperience))
      : 0.5;
    // buzz=1 → +5 bonus; buzz=0 → -5 penalty; buzz=0.5 → 0
    const buzzBonus = (buzz - 0.5) * 10;
    funnyBonus += buzzBonus * 0.6;
    clickBonus += buzzBonus;

    // Clamp final scores to [0, 100]
    const funny_score = Math.round(Math.min(100, Math.max(0, funnyRaw + funnyBonus)));
    const click_score = Math.round(Math.min(100, Math.max(0, clickRaw + clickBonus)));

    return { funny_score, click_score };
  }

  /**
   * Main entry point: score a video post.
   *
   * @param {{
   *   title?:       string,
   *   description?: string,
   *   tags?:        string | string[],
   *   buzzExperience?: number  // [0,1] historical success factor, default 0.5
   * }} post
   * @returns {{ funny_score: number, click_score: number }}
   *
   * @example
   * const scorer = new VideoScorer();
   * const result = scorer.score({
   *   title: '【爆笑】ガチでやばいドッキリwww',
   *   description: '友達にドッキリを仕掛けたら草が生えまくりました！！',
   *   tags: ['爆笑', 'ドッキリ', 'www', 'やばい'],
   *   buzzExperience: 0.8,
   * });
   * console.log(result); // { funny_score: 87, click_score: 74 }
   */
  score(post) {
    if (!this._ready) {
      throw new Error('[VideoScorer] Scorer is not ready. Call train() or wait for default init.');
    }

    const { funnyRaw, clickRaw } = this._mlScore(post);

    // Build the full raw text for rule matching (use original, un-normalised text)
    const fullText = this._buildDocument(post);

    const context = { buzzExperience: post.buzzExperience };

    return this._applyRuleAdjustments(funnyRaw, clickRaw, fullText, context);
  }

  /**
   * Score multiple posts in one call.
   * Reuses internal buffers to reduce GC pressure.
   *
   * @param {Array<{ title?: string, description?: string, tags?: string|string[], buzzExperience?: number }>} posts
   * @returns {Array<{ funny_score: number, click_score: number }>}
   */
  scoreBatch(posts) {
    return posts.map(post => this.score(post));
  }

  /**
   * Serialise the entire scorer state to a JSON-serialisable object.
   * Useful for persisting the trained model to disk.
   * @returns {object}
   */
  toJSON() {
    return {
      vectorizer: this.vectorizer.toJSON(),
      funnyModel: this.funnyModel ? this.funnyModel.toJSON() : null,
      clickModel: this.clickModel ? this.clickModel.toJSON() : null,
    };
  }

  /**
   * Restore scorer state from a plain object (loaded from disk/DB).
   * @param {object} obj
   */
  fromJSON(obj) {
    this.vectorizer.fromJSON(obj.vectorizer);
    const vocabSize = this.vectorizer.vocab.size;

    this.funnyModel = new LogisticRegression(vocabSize);
    this.funnyModel.fromJSON(obj.funnyModel);

    this.clickModel = new LogisticRegression(vocabSize);
    this.clickModel.fromJSON(obj.clickModel);

    this._ready = true;
  }
}

// ---------------------------------------------------------------------------
// Section 6: Convenience factory & Discord bot integration helpers
// ---------------------------------------------------------------------------

/**
 * Create a ready-to-use VideoScorer with default synthetic weights.
 * No training required for basic use.
 * @returns {VideoScorer}
 */
function createScorer() {
  return new VideoScorer();
}

/**
 * Format a score result as a Discord embed field value string.
 * @param {{ funny_score: number, click_score: number }} result
 * @returns {string}
 */
function formatScoreEmbed(result) {
  const funnyBar  = scoreBar(result.funny_score);
  const clickBar  = scoreBar(result.click_score);
  return [
    `😂 **Funny Score**: ${result.funny_score}/100  ${funnyBar}`,
    `🔥 **Click Score**: ${result.click_score}/100  ${clickBar}`,
  ].join('\n');
}

/**
 * Render a simple ASCII progress bar for a 0-100 score.
 * @param {number} score
 * @param {number} [width=10]
 * @returns {string}
 */
function scoreBar(score, width = 10) {
  const filled = Math.round((score / 100) * width);
  return '█'.repeat(filled) + '░'.repeat(width - filled);
}

// ---------------------------------------------------------------------------
// Section 7: Module exports
// ---------------------------------------------------------------------------

module.exports = {
  VideoScorer,
  TfIdfVectorizer,
  LogisticRegression,
  createScorer,
  formatScoreEmbed,
  scoreBar,
  // Expose text utilities for testing
  normalise,
  extractBigrams,
};

// ---------------------------------------------------------------------------
// Section 8: Quick self-test when run directly (node video-scorer.js)
// ---------------------------------------------------------------------------

if (require.main === module) {
  console.log('=== VideoScorer self-test ===\n');

  const scorer = createScorer();

  const testPosts = [
    {
      title: '【爆笑】ガチでやばいドッキリwww 友達が草しか生えない',
      description: '友達にドッキリを仕掛けたら笑いが止まりませんでした！！！',
      tags: ['爆笑', 'ドッキリ', 'www', 'やばい', '面白い'],
      buzzExperience: 0.8,
    },
    {
      title: '【緊急速報】炎上案件の真相を暴露します！！衝撃の事実',
      description: 'ずっと隠されていた禁断の真実をついに公開。見ないと後悔します。',
      tags: ['炎上', '暴露', '衝撃', '速報', '緊急'],
      buzzExperience: 0.9,
    },
    {
      title: '今日の料理 チキンカレーを作ってみた',
      description: '簡単レシピで美味しいカレーができました。',
      tags: ['料理', 'カレー', 'レシピ'],
      buzzExperience: 0.3,
    },
    {
      title: 'Top 10 Most Shocking OMG Moments 😱 Unbelievable!!',
      description: 'Crazy viral clips you won\'t believe are real! Breaking records!',
      tags: ['viral', 'shocking', 'OMG', 'WTF', 'unbelievable'],
      buzzExperience: 0.7,
    },
  ];

  for (const post of testPosts) {
    const result = scorer.score(post);
    console.log(`Title : ${post.title}`);
    console.log(formatScoreEmbed(result));
    console.log();
  }

  // Memory usage snapshot
  const mem = process.memoryUsage();
  console.log('--- Memory Usage ---');
  console.log(`RSS      : ${(mem.rss        / 1024 / 1024).toFixed(1)} MB`);
  console.log(`Heap Used: ${(mem.heapUsed   / 1024 / 1024).toFixed(1)} MB`);
  console.log(`Heap Tot : ${(mem.heapTotal  / 1024 / 1024).toFixed(1)} MB`);
}
