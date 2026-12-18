# @title Toxic Comment Checker • Run this cell to open the app
source = "YouToxic English" # @param ["YouToxic English", "Upload training CSV", "Load saved model"]
show_training_details = False # @param {type:"boolean"}
# @markdown Use the default corpus or upload a labeled CSV with Text and IsToxic.
# @markdown Use Bulk CSV inside the app to check new comments.

import hashlib
import io
import json
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

# Kogelnik & Kern, YouToxic English (2019), CC BY 4.0.
# https://doi.org/10.5281/zenodo.2586669
DATA_URL = "https://zenodo.org/records/2586669/files/youtoxic_english_1000.csv?download=1"
CATEGORY_NAMES = {
    "IsAbusive": "Abusive", "IsThreat": "Threat", "IsProvocative": "Provocative",
    "IsObscene": "Obscene", "IsHatespeech": "Hate speech", "IsRacist": "Racist",
    "IsNationalist": "Nationalist", "IsSexist": "Sexist", "IsHomophobic": "Homophobic",
    "IsReligiousHate": "Religious hate", "IsRadicalism": "Radicalism",
}
EXAMPLES = ["You are an idiot and I hate you", "Thank you for sharing your thoughts."]


def upload_one():
    from google.colab import files
    uploaded = files.upload()
    if len(uploaded) != 1:
        raise ValueError("Choose one file and run the cell again.")
    return next(iter(uploaded.values()))


def read_labels(series):
    labels = series.astype("string").str.strip().str.lower()
    values = labels.map({
        "true": True, "1": True, "1.0": True, "yes": True, "toxic": True,
        "false": False, "0": False, "0.0": False, "no": False, "non-toxic": False,
    })
    if values.isna().any():
        raise ValueError(f"Check the values in {series.name}. Use True/False or 1/0.")
    return values.astype(bool)


def load_training_data(source):
    if source == "YouToxic English":
        try:
            with urlopen(DATA_URL, timeout=25) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != "3baf46876ef323115a0c8c91e28b82f0c61bb6e9eb72011ef7f726a6f706ef62":
                raise ValueError("The source file changed.")
        except (OSError, ValueError) as error:
            print(f"Dataset download failed ({error}). Choose your Toxic_comment CSV.")
            content = upload_one()
    else:
        content = upload_one()
    return pd.read_csv(io.BytesIO(content), encoding="utf-8-sig", keep_default_na=False)


def coefficients(classifier):
    return {
        "weights": classifier.coef_[0].round(9).tolist(),
        "bias": float(classifier.intercept_[0]),
    }


def train_checker(data, details=False):
    data = data.copy()
    data.columns = data.columns.str.strip()
    if not {"Text", "IsToxic"}.issubset(data):
        raise ValueError("Training needs Text and IsToxic columns. Use Bulk CSV for unlabeled comments.")
    data = data.replace(r"^\s*$", np.nan, regex=True)
    if details:
        display(data.head())
        print("Missing values by column")
        print(data.isna().sum())
    data = data.dropna(subset=["Text", "IsToxic"]).reset_index(drop=True)
    data["IsToxic"] = read_labels(data["IsToxic"])
    data["Text"] = data["Text"].astype(str)
    counts = data["IsToxic"].value_counts()
    if len(counts) != 2 or counts.min() < 5:
        raise ValueError("Provide at least five toxic and five non-toxic examples.")

    # Keep a single holdout set for all three binary classifiers.
    train, test = train_test_split(data, test_size=0.20, random_state=42, stratify=data.IsToxic)
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(train.Text)
    X_test = vectorizer.transform(test.Text)
    model = LogisticRegression(max_iter=1000)
    classifiers = {
        "Logistic Regression": model,
        "Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(random_state=42, max_iter=5000),
    }
    metrics = []
    for name, classifier in classifiers.items():
        classifier.fit(X_train, train.IsToxic)
        predicted = classifier.predict(X_test)
        report = classification_report(test.IsToxic, predicted, labels=[False, True],
                                       target_names=["Non-Toxic", "Toxic"],
                                       output_dict=True, zero_division=0)
        metrics.append({
            "name": name, "accuracy": accuracy_score(test.IsToxic, predicted),
            "f1": report["Toxic"]["f1-score"], "precision": report["Toxic"]["precision"],
            "recall": report["Toxic"]["recall"], "macro": report["macro avg"]["f1-score"],
            "matrix": confusion_matrix(test.IsToxic, predicted, labels=[False, True]).tolist(),
        })

    # Different labels can apply to one comment. Train each with known labels only.
    categories = []
    for column, name in CATEGORY_NAMES.items():
        if column not in data or data[column].isna().all():
            continue
        known = read_labels(data[column].dropna())
        training_values = known.reindex(train.index)
        mask = training_values.notna().to_numpy()
        labels = training_values.dropna().astype(bool)
        category = {"name": name, "count": int(known.sum()), "examples": int(labels.sum())}
        if min(labels.sum(), (~labels).sum()) >= 5:
            detector = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
            detector.fit(X_train[mask], labels)
            category.update(coefficients(detector))
        categories.append(category)

    if details:
        print(f"{len(train)} training comments  |  {len(test)} test comments")
        print(classification_report(test.IsToxic, model.predict(X_test), labels=[False, True],
                                    target_names=["Non-Toxic", "Toxic"], zero_division=0))
        print("Logistic Regression confusion matrix")
        print(np.array(metrics[0]["matrix"]))
        print("Category counts")
        print({item["name"]: item["count"] for item in categories})
        for text, scores in zip(EXAMPLES, model.predict_proba(vectorizer.transform(EXAMPLES))):
            print(f"{text}  |  {'Toxic' if scores[1] > 0.5 else 'Non-Toxic'}  |  {scores[1]:.2%}")

    # Plain numeric weights allow the browser to score comments offline.
    return {
        "format": "toxicity-tfidf-v1", "terms": vectorizer.get_feature_names_out().tolist(),
        "idf": vectorizer.idf_.round(9).tolist(), "stop": sorted(ENGLISH_STOP_WORDS),
        "binary": coefficients(model), "categories": categories, "metrics": metrics,
        "training": len(train), "testing": len(test), "toxic": int(counts[True]),
    }


def prepare_model():
    if source == "Load saved model":
        saved = json.loads(upload_one().decode("utf-8-sig"))
        if not isinstance(saved, dict) or saved.get("format") != "toxicity-tfidf-v1":
            raise ValueError("Choose a JSON file exported by Save model.")
        return saved
    return train_checker(load_training_data(source), show_training_details)



# Browser interface. No third-party scripts, services or API keys.
APP_HTML = r'''<style>
#checker {
  --ink:#182235; --sub:#53637a; --line:#dce3ed; --brand:#5145d9; --pale:#f2f0ff;
  --green:#087557; --red:#b33246; --gold:#966000;
  color:var(--ink); background:#f4f6fb; color-scheme:light;
  font:15px/1.5 "Segoe UI",Arial,sans-serif; padding:clamp(12px,3vw,38px);
  container-type:inline-size; text-align:left;
}
#checker * {box-sizing:border-box; font-family:inherit}
#checker [hidden] {display:none !important}
#checker :is(h1,h2,h3,p) {margin:0; padding:0; color:inherit; line-height:1.35}
#checker h1 {font-size:clamp(20px,3.2vw,27px); letter-spacing:-.7px; font-weight:720}
#checker h2 {font-size:19px; letter-spacing:-.35px; font-weight:700}
#checker h3 {font-size:15px; font-weight:650}
#checker .wrap {max-width:1030px; margin:auto}
#checker .row {display:flex; gap:10px; align-items:center; flex-wrap:wrap}
#checker .spread {justify-content:space-between}
#checker .brand {display:flex; gap:13px; align-items:center}
#checker .logo {position:relative; width:43px; height:38px; background:var(--brand); border-radius:13px 13px 13px 3px; flex-shrink:0}
#checker .logo:after {content:''; position:absolute; width:16px; height:8px; top:11px; left:12px; transform:rotate(-45deg); border-left:3px solid white; border-bottom:3px solid white}
#checker .sub {font-size:13px; color:var(--sub); line-height:1.55}
#checker .muted {font-size:12px; color:var(--sub)}
#checker .top {margin-bottom:18px}
#checker nav {display:flex; gap:clamp(12px,3.2vw,32px); border-bottom:1px solid #d0d8e6; margin-bottom:20px; overflow-x:auto}
#checker :is(button, select, .file) {
  display:inline-flex; justify-content:center; align-items:center; padding:10px 15px;
  border:1px solid #cbd4e1; border-radius:9px; cursor:pointer;
  background:white; color:var(--ink); line-height:1.3; font-size:14px; font-weight:600;
  white-space:nowrap; min-height:39px; height:auto; max-width:100%; margin:0;
}
#checker button:hover:not(:disabled),#checker .file:hover {background:#eef0fb; border-color:#afa9ec}
#checker :focus-visible {outline:3px solid #9e97fa; outline-offset:3px}
#checker button:disabled {cursor:default; color:#959fb0; opacity:.75}
#checker button.primary,#checker .file.primary {background:var(--brand); color:#fff; border-color:var(--brand)}
#checker button.primary:hover:not(:disabled),#checker .file.primary:hover {background:#3f34b8}
#checker nav button {border:0; background:none; padding:11px 2px; border-radius:0; color:var(--sub); border-bottom:3px solid transparent}
#checker nav button[aria-pressed=true] {color:var(--brand); border-color:var(--brand)}
#checker .panel {border:1px solid var(--line); border-radius:16px; background:white; padding:clamp(15px,2.7vw,26px); box-shadow:0 3px 6px #22335d05; min-width:0}
#checker .grid {display:grid; grid-template-columns:1fr 1fr; gap:16px}
#checker .stack {display:grid; gap:16px; min-width:0}
#checker .space {margin-top:16px}
#checker .sm {margin-top:7px}
#checker textarea {
  border:1px solid #cbd4e1; background:#fbfcff; border-radius:11px; padding:15px; width:100%;
  resize:vertical; display:block; min-height:124px; color:var(--ink); font-size:16px; line-height:1.55; margin:16px 0;
}
#checker textarea:focus {border-color:var(--brand); outline:3px solid #eceafd}
#checker .example {background:none; border:0; color:var(--brand); font-weight:600; font-size:13px; padding:3px; min-height:24px}
#checker .stat {font-size:29px; font-weight:700; letter-spacing:-.8px; font-variant-numeric:tabular-nums}
#checker .red {color:var(--red)}
#checker .green {color:var(--green)}
#checker .gold {color:var(--gold)}
#checker .meter {width:100%; height:12px; margin:14px 0 5px; border-radius:10px; background:linear-gradient(90deg,#12ac87 0% 35%,#efb439 35% 65%,#dd5265 65% 100%); position:relative}
#checker .pin {height:20px; width:8px; top:-4px; position:absolute; background:#162039; box-shadow:0 0 0 2px white; border-radius:5px; transform:translateX(-50%)}
#checker .badge {display:inline-block; border-radius:7px; padding:4px 9px; background:#f0f2f6; color:var(--sub); font-size:13px; font-weight:650}
#checker .badge.red {background:#ffedf0; color:#a7243d}
#checker .badge.green {background:#e2f7ef; color:#11634c}
#checker .badge.violet {background:var(--pale); color:#4c41be}
#checker .copy {white-space:pre-wrap; overflow-wrap:anywhere; margin-top:7px; max-height:145px; overflow-y:auto}
#checker mark {background:#ffe1e5; color:#8d1834; border-radius:4px; padding:1px 2px}
#checker .callout {background:#f1f0ff; border-left:3px solid var(--brand); color:#2e286a; padding:13px 15px; border-radius:3px 10px 10px 3px; overflow-wrap:anywhere}
#checker .callout p {font-size:14px; margin-top:5px}
#checker .nums {display:grid; grid-template-columns:repeat(3,1fr); gap:10px}
#checker .nums div {padding:12px 16px; border-radius:11px; background:#f5f7fb}
#checker .nums span {display:block; font-size:13px; color:var(--sub)}
#checker .bar {height:9px; border-radius:6px; background:#e9edf4; overflow:hidden; margin:6px 0 12px; display:flex}
#checker .bar i {background:var(--brand); height:100%}
#checker .chartrow {display:grid; grid-template-columns:106px 1fr 42px; align-items:center; gap:10px; margin-top:8px; font-size:13px}
#checker .chartrow .bar {margin:0}
#checker .chartrow b {text-align:right}
#checker .scroll {overflow-x:auto; margin-top:12px}
#checker table {border-collapse:collapse; width:100%; color:var(--ink); margin:0; text-align:left; font-size:13px; border:0}
#checker th,#checker td {text-align:left; font-weight:400; border:0; border-bottom:1px solid var(--line); padding:10px; background:white; vertical-align:top}
#checker th {font-weight:650; background:#f3f5fa; white-space:nowrap; color:var(--sub)}
#checker td {overflow-wrap:anywhere; max-width:300px; min-width:64px}
#checker td.comment {min-width:160px; white-space:pre-wrap; max-width:350px}
#checker td .badge {white-space:nowrap}
#checker details {margin-top:15px}
#checker summary {cursor:pointer; color:var(--brand); font-weight:600}
#checker .foot {display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; padding:16px 2px 0; font-size:12px; color:var(--sub)}
#checker a {color:var(--brand)}
#checker .notice {color:var(--red); margin:8px 0; font-size:14px; overflow-wrap:anywhere}
#checker .file {position:relative; overflow:hidden}
#checker .file input {position:absolute; opacity:0; inset:0; width:100%; height:100%; cursor:pointer}
#checker .file:focus-within {outline:3px solid #9e97fa; outline-offset:2px}
#checker .matrix td {font-size:16px; font-weight:600; color:#4337aa; background:#edeaff}
#checker .matrix td.miss {background:#fff1f2; color:#9d3647}
#checker .loading {padding:25px; white-space:normal}
@container (max-width:720px) {
  #checker .grid {grid-template-columns:1fr}
  #checker .nums div {padding:10px}
  #checker .stat {font-size:24px}
  #checker .nums span {font-size:12px}
  #checker .nums {gap:5px}
  #checker nav {gap:16px}
}
@media print {
  #checker {background:white; padding:0}
  #checker nav,#checker button,#checker .file,#checker select,#checker #pageInfo {display:none}
  #checker .panel {box-shadow:none; border:0; padding:6px}
  #checker .scroll {overflow:visible}
  #checker tr {break-inside:avoid}
  #checker * {print-color-adjust:exact}
}
</style>


<div id="checker">
<div class="wrap">
<header class="row spread top">
  <div class="brand"><span class="logo" aria-hidden="true"></span>
    <div><h1>Toxic Comment Checker</h1><p class="sub">English comment analysis</p></div>
  </div>
  <span id="modelInfo" class="sub"></span>
</header>
<div id="loading" class="panel loading">Run the notebook cell to activate the checker, or open the offline HTML file.</div>
<main hidden id="app">
<nav aria-label="Analysis tools">
  <button data-tab="single" aria-pressed="true">Check comment</button>
  <button data-tab="bulk">Bulk CSV</button>
  <button data-tab="dashboard">Dashboard &amp; history</button>
  <button data-tab="models">Models</button>
</nav>
<section id="single" class="grid">
  <div class="panel">
    <div class="row spread"><h2><label for="comment">Your comment</label></h2><span class="sub" id="count"></span></div>
    <textarea id="comment" rows="4" placeholder="Type or paste an English comment" maxlength="10000"></textarea>
    <div class="row"><button id="check" class="primary">Check toxicity</button><button id="clear">Clear</button></div>
    <div class="row space"><span class="sub">Try an example</span><button class="example" id="exampleA">Harsh feedback</button><button class="example" id="exampleB">Thank you</button></div>
    <div class="notice" id="checkError" role="alert"></div>
  </div>
  <div class="panel" id="result" aria-live="polite"></div>
</section>
<section id="bulk" class="stack" hidden>
  <div class="panel">
    <h2>Check a CSV file</h2>
    <p class="sub sm">Use a UTF-8 CSV with a Text or Comment column. You can also choose a column after loading the file.</p>
    <div class="row space">
      <label class="file">Choose CSV<input id="csvFile" type="file" accept=".csv,text/csv" aria-label="Choose CSV"></label>
      <button class="example" id="getTemplate">Download sample CSV</button>
    </div>
    <div id="columnPicker" hidden>
      <p class="sub space" id="fileInfo"></p>
      <div class="row sm"><label for="column">Comment column</label><select id="column"></select><button id="runBatch" class="primary">Analyze CSV</button></div>
    </div>
    <div id="batchStatus" role="status" class="sub sm"></div>
    <div id="batchError" class="notice" role="alert"></div>
  </div>
  <div id="batchResult" class="panel" hidden></div>
</section>
<section id="dashboard" class="stack" hidden>
  <div class="panel">
    <div class="row spread"><h2>Session overview</h2><button id="resetHistory">Clear history</button></div>
    <div id="summary"></div>
  </div>
  <div id="historyPanel" class="panel"></div>
</section>
<section id="models" class="stack" hidden>
  <div class="panel">
    <div class="row spread"><h2>Model comparison</h2>
      <div class="row"><button id="saveModel" class="primary">Save model</button>
      <label class="file">Load model<input id="loadModel" type="file" accept=".json,application/json" aria-label="Load model"></label></div>
    </div>
    <div id="modelStatus" role="status" class="sub sm"></div>
    <div id="modelError" class="notice" role="alert"></div>
    <div id="modelStats"></div>
  </div>
  <div class="grid">
    <div class="panel"><h2>Confusion matrix</h2>
      <select id="matrixModel" aria-label="Matrix classifier" style="margin-top:12px"></select>
      <div id="matrix"></div>
    </div>
    <div class="panel"><h2>Category labels</h2><p class="sub sm">Counts in the labeled dataset. A comment can have several labels.</p><div id="categoryChart"></div></div>
  </div>
</section>
<div class="foot"><span>History lasts until this page or cell reloads.</span><span id="credit"></span></div>
</main>
</div>
</div>
<div id="weights" hidden style="display:none">__MODEL__</div>
<script>
(() => {
'use strict';
// Numeric models only. A model file never supplies executable code.
const categories = ['Abusive','Threat','Provocative','Obscene','Hate speech','Racist',
                    'Nationalist','Sexist','Homophobic','Religious hate','Radicalism'];
const classifierNames = ['Logistic Regression','Naive Bayes','Linear SVM'];
function makeScorer(spec) {
  const valid = ok => { if (!ok) throw Error('Invalid model. Choose a JSON file from Save model.'); };
  valid(spec && spec.format === 'toxicity-tfidf-v1' && Array.isArray(spec.terms));
  const length = spec.terms.length;
  const numeric = a => Array.isArray(a) && a.length === length &&
    a.every(x => Number.isFinite(x) && Math.abs(x) < 1e6);
  const linear = m => m && numeric(m.weights) && Number.isFinite(m.bias);
  const count = n => Number.isSafeInteger(n) && n >= 0;
  valid(length > 0 && length <= 5000 && spec.terms.every(x => typeof x === 'string') &&
        Array.isArray(spec.stop) && spec.stop.every(x => typeof x === 'string') &&
        numeric(spec.idf) && spec.idf.every(x => x > 0) && linear(spec.binary));
  valid([spec.training,spec.testing,spec.toxic].every(count) && spec.testing > 0 &&
        spec.training > 0 && spec.toxic <= spec.training + spec.testing);
  valid(Array.isArray(spec.categories) && spec.categories.length <= categories.length &&
        spec.categories.every(c => categories.includes(c.name) && count(c.count) &&
        count(c.examples) && c.count <= spec.training + spec.testing &&
        (c.weights === undefined || linear(c))));
  valid(Array.isArray(spec.metrics) && spec.metrics.length === 3 && spec.metrics.every((m,i) =>
    m.name === classifierNames[i] && ['accuracy','precision','recall','f1','macro'].every(k =>
      Number.isFinite(m[k]) && m[k] >= 0 && m[k] <= 1) &&
    Array.isArray(m.matrix) && m.matrix.length === 2 && m.matrix.every(row =>
      Array.isArray(row) && row.length === 2 && row.every(count))));

  const terms = new Map(spec.terms.map((term,i) => [term,i]));
  const stop = new Set(spec.stop);
  function features(text) {
    // Match scikit-learn's lowercased word tokens, English stopwords, bigrams and L2 norm.
    const words = (text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || []).filter(w => !stop.has(w));
    const values = new Map();
    function include(term) {
      const id = terms.get(term);
      if (id !== undefined) values.set(id,(values.get(id) || 0) + 1);
    }
    words.forEach((word,i) => {
      include(word);
      if (i) include(words[i-1] + ' ' + word);
    });
    let squared = 0;
    for (const [id,frequency] of values) {
      const tfidf = frequency * spec.idf[id];
      squared += tfidf * tfidf;
      values.set(id,tfidf);
    }
    const norm = Math.sqrt(squared) || 1;
    for (const [id,value] of values) values.set(id,value / norm);
    return values;
  }
  function probability(weights,features) {
    let logit = weights.bias;
    for (const [index,value] of features) logit += weights.weights[index] * value;
    return 1 / (1 + Math.exp(-logit));
  }
  return text => {
    const vector = features(text);
    const score = probability(spec.binary,vector);
    const matches = spec.categories.filter(c => c.weights && vector.size &&
      probability(c,vector) > 0.5).map(c => c.name);
    const phrases = findPhrases(text);
    const tags = [...new Set([...matches,...phrases.map(p => p.type)])];
    return {score, known:vector.size > 0, matches, phrases, tags};
  };
}

// Phrase matches complement the classifiers and stay identifiable in the report.
const phraseRules = [
  ['Threat',/\b(?:i(?:'ll| will| am going to| want to)|we(?:'ll| will))\s+(?:kill|hurt|attack|beat up|destroy)\s+(?:you|them|him|her)\b|\b(?:go die|death to you)\b/gi],
  ['Abusive',/\b(?:idiots?|morons?|stupid|dumb(?:ass)?|losers?|fools?|pathetic|worthless|jerks?|imbeciles?|trash|brainless|shut up|hate you|disgusting|scumbags?|clowns?)\b/gi],
  ['Obscene',/\b(?:bullshit|damn|crap|shit(?:ty)?|assholes?|fuck(?:ing|ed|er|ers)?)\b/gi],
  ['Hate speech',/\b(?:all|those)\s+(?:immigrants|foreigners|refugees|women|men)\s+(?:are|should be)\s+(?:inferior|worthless|trash|stupid|banned)\b/gi],
  ['Racist',/\b(?:inferior race|racial superiority|white supremacy|subhuman race)\b/gi],
  ['Provocative',/\b(?:cry harder|nobody asked you|come at me|what a joke)\b/gi]
];
function findPhrases(text) {
  const spans = [];
  for (const [type,rule] of phraseRules) {
    for (const match of text.matchAll(rule)) {
      spans.push({type,text:match[0],start:match.index,end:match.index + match[0].length});
    }
  }
  return spans.sort((a,b) => a.start-b.start || b.end-a.end);
}
function politeAlternative(text,analysis) {
  if (!analysis.phrases.length && !(analysis.known && analysis.score > 0.5)) return '';
  if (analysis.phrases.some(p => ['Threat','Hate speech','Racist'].includes(p.type))) {
    return 'I am upset. I need a moment before we continue this conversation.';
  }
  if (/\bshut up\b/i.test(text)) return 'Could we pause for a moment and let everyone speak?';
  if (/\b(?:you|you.re|your)\b/i.test(text) && /\b(?:idiot|moron|hate you|loser|worthless|jerk|stupid)\b/i.test(text)) {
    return 'I disagree with your point. Could you explain how you reached that conclusion?';
  }
  const softened = text.replace(/\b(?:stupid|idiotic|dumb|ridiculous|useless|pathetic)\b/gi,'unconvincing')
    .replace(/\b(?:trash|crap|bullshit|garbage)\b/gi,'something that needs improvement')
    .replace(/\b(?:damn|fucking)\s+/gi,'').replace(/!{2,}/g,'.').trim();
  if (softened && softened !== text && !findPhrases(softened).length) return softened;
  if (/\b(?:idea|project|work|design|video|post|proposal)\b/i.test(text)) {
    return 'I have some concerns about this ' + text.match(/\b(?:idea|project|work|design|video|post|proposal)\b/i)[0].toLowerCase() + '. Could we discuss how to improve it?';
  }
  return 'I see this differently. Can we talk about the specific issue?';
}

// Read quoted commas, double quotes, Windows line endings and multiline comments.
function parseCSV(input) {
  const text = input.replace(/^\uFEFF/,'');
  const rows = [];
  let field = '', row = [], quoted = false, closed = false;
  for (let i=0; i<text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch !== '"') field += ch;
      else if (text[i+1] === '"') { field += '"'; i++; }
      else { quoted = false; closed = true; }
      continue;
    }
    if (ch === ',' || ch === '\n' || ch === '\r') {
      row.push(field);
      field = '';
      closed = false;
      if (ch !== ',') {
        if (row.length > 1 || row[0].trim()) rows.push(row);
        row = [];
        if (ch === '\r' && text[i+1] === '\n') i++;
      }
    } else if (closed && !/\s/.test(ch)) {
      throw Error('Unexpected text after a quoted CSV field.');
    } else if (!field && ch === '"' && !closed) quoted = true;
    else if (!closed) field += ch;
  }
  if (quoted) throw Error('A quoted CSV field is missing its closing quote.');
  if (field.length || row.length || closed) rows.push([...row,field]);
  if (rows.length < 2) throw Error('Include a column header and at least one comment.');
  if (rows.some(r => r.length !== rows[0].length)) {
    throw Error('Rows have different column counts. Put comments containing commas in double quotes.');
  }
  return rows;
}
function csvText(rows) {
  function quote(value) {
    let text = String(value);
    if (/^\s*[=+@\-\t\r]/.test(text)) text = "'" + text;
    return '"' + text.replace(/"/g,'""') + '"';
  }
  return '\uFEFF' + rows.map(row => row.map(quote).join(',')).join('\r\n');
}
function analyze(text,scoreText,source,row='') {
  const result = scoreText(text);
  const label = !result.known ? 'Unscored' : result.score > 0.5 ? 'Toxic' : 'Non-Toxic';
  return {text,source,row,label,...result,suggestion:politeAlternative(text,result)};
}
function reportRows(entries) {
  return [['Source','Data row','Comment','Prediction','Toxicity (%)','Model categories',
           'Phrase categories','Highlighted phrases','Polite suggestion'],...entries.map(r =>
    [r.source,r.row,r.text,r.label,r.known ? (r.score*100).toFixed(2) : '',
     r.matches.join(' | '),[...new Set(r.phrases.map(p => p.type))].join(' | '),
     r.phrases.map(p => p.text).join(' | '),r.suggestion])];
}


const root = document.getElementById('checker');
const el = id => root.querySelector('#'+id);
const set = (id,text) => { el(id).textContent = text; };
const html = (id,markup) => { el(id).innerHTML = markup; };
const click = (id,fn) => { el(id).onclick = fn; };
const esc = text => String(text).replace(/[&<>"']/g,c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct = (fraction,digits=1) => (fraction*100).toFixed(digits)+'%';
const num = n => n.toLocaleString('en-US');
const tone = label => label === 'Toxic' ? 'red' : label === 'Non-Toxic' ? 'green' : '';
const badge = label => '<span class="badge '+tone(label)+'">'+esc(label)+'</span>';
const scoreLabel = r => r.known ? pct(r.score,2) : '—';
let model, scoreText, session = [], batch = [], csv = null;
function download(name,data,type) {
  const link = document.createElement('a');
  const url = URL.createObjectURL(new Blob([data], {type}));
  link.href = url;
  link.download = name;
  root.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url),30000);
}
const csvDownload = (name,rows) => download(name+'.csv',csvText(rows),'text/csv;charset=utf-8');
function highlighted(r) {
  let end = 0, markup = '';
  for (const p of r.phrases) {
    if (p.start < end) continue;
    markup += esc(r.text.slice(end,p.start))+'<mark title="'+esc(p.type)+'">'+esc(p.text)+'</mark>';
    end = p.end;
  }
  return markup+esc(r.text.slice(end));
}
function showResult(r,preview) {
  const color = r.score < .35 ? 'green' : r.score < .65 ? 'gold' : 'red';
  const tags = r.tags.map(t => '<span class="badge violet">'+esc(t)+'</span>').join('');
  const flags = [...new Set(r.phrases.map(p => p.type))];
  html('result','<div class="row spread"><h2>'+(preview?'Example result':'Analysis')+'</h2>'+badge(r.label)+'</div>'+
    (r.known ? '<div class="row sm"><strong class="stat '+color+'">'+scoreLabel(r)+'</strong><span class="sub">Toxicity score</span></div>'+
      '<div class="meter" role="meter" aria-label="Toxicity" aria-valuemin="0" aria-valuemax="100" aria-valuenow="'+r.score*100+'"><span class="pin" style="left:'+pct(r.score,3)+'"></span></div>'+
      '<div class="row spread muted"><span>0% · Low</span><span>Review near 50%</span><span>High · 100%</span></div>' :
      '<p class="sub space">No words matched the training vocabulary. Try a longer English comment.</p>')+
    '<div class="copy space">'+highlighted(r)+'</div>'+
    (tags ? '<div class="row sm">'+tags+'</div>' : '<p class="sub sm">No category flags.</p>')+
    '<p class="muted sm">Model flags · '+esc(r.matches.join(', ') || 'None')+'<br>Highlighted phrases · '+esc(flags.join(', ') || 'None')+'</p>'+
    (r.suggestion ? '<div class="callout space"><h3>Try a calmer reply</h3><p>'+esc(r.suggestion)+'</p></div>' : '')+
    '<details><summary>How to read this result</summary><p class="sub sm">The Logistic Regression model labels scores above 50% as toxic. A score estimates the model’s prediction, not how severe a comment is. Independent category models and a short phrase list can disagree with the overall label. Check the context, especially for quotes and jokes. Suggested replies use templates.</p></details>');
}
function onEdit() {
  const n = el('comment').value.length;
  set('count',num(n)+' / 10,000');
  set('checkError','');
  html('result','<h2>Analysis</h2><p class="sub space">Choose Check toxicity to see the score, highlighted phrases and any category flags.</p>');
}
function check(preview=false) {
  const text = el('comment').value.trim();
  if (!text) { set('checkError','Enter a comment first.'); el('comment').focus(); return; }
  set('checkError','');
  const record = analyze(text,scoreText,'Single');
  if (!preview) session.push(record);
  showResult(record,preview);
}
function example(text) { el('comment').value=text; onEdit(); check(true); }
el('comment').oninput = onEdit;
el('comment').onkeydown = e => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); check(); } };
click('check',() => check());
click('clear',() => { el('comment').value=''; onEdit(); el('comment').focus(); });
click('exampleA',() => example('You are an idiot and I hate you'));
click('exampleB',() => example('Thank you for sharing your thoughts.'));

function bar(label,value,max) {
  return '<div class="chartrow"><span>'+esc(label)+'</span><div class="bar"><i style="width:'+pct(value/(max||1),3)+'"></i></div><b>'+num(value)+'</b></div>';
}
function counts(entries) {
  const total = entries.length, toxic = entries.filter(r=>r.label==='Toxic').length;
  const clean = entries.filter(r=>r.label==='Non-Toxic').length;
  return {total,toxic,clean,unknown:total-toxic-clean};
}
function overview(entries) {
  const {total,toxic,clean,unknown} = counts(entries);
  const tags = categories.map(t => [t,entries.filter(r=>r.tags.includes(t)).length])
    .filter(pair=>pair[1]).sort((a,b)=>b[1]-a[1]);
  const stat = (title,n,c) => '<div><span>'+title+'</span><strong class="stat '+c+'">'+num(n)+'</strong></div>';
  return '<div class="nums space">'+stat('Total checked',total,'')+stat('Toxic',toxic,'red')+stat('Non-Toxic',clean,'green')+'</div>'+
    (total ? '<div class="bar space"><i style="background:var(--red);width:'+pct(toxic/total,3)+'"></i><i style="background:var(--green);width:'+pct(clean/total,3)+'"></i></div>'+
      '<p class="sub">'+pct(toxic/total)+' toxic · '+pct(clean/total)+' non-toxic · '+num(unknown)+' unscored</p>' :
      '<p class="sub space">Choose Check toxicity or Analyze CSV to start your history. Example previews are excluded.</p>')+
    (tags.length ? '<h3 class="space">Comments flagged by category</h3><p class="sub">Model and phrase flags are combined. Categories may overlap.</p>'+tags.map(t=>bar(t[0],t[1],total)).join('') : '');
}
function renderTable(id,entries,title,page=0) {
  const size=8, start=page*size, stop=Math.min(start+size,entries.length);
  const host=el(id);
  const rows=entries.slice(start,stop).map(r =>
    '<tr><td>'+esc(r.source)+(r.row ? ' · '+r.row : '')+'</td><td class="comment">'+highlighted(r)+
    (r.suggestion ? '<details><summary>Polite reply</summary>'+esc(r.suggestion)+'</details>' : '')+
    '</td><td>'+badge(r.label)+'</td><td>'+scoreLabel(r)+'</td><td>'+esc(r.tags.join(', ')||'—')+'</td></tr>').join('');
  host.innerHTML='<div class="row spread"><h2>'+title+'</h2><button class="primary export">Download CSV report</button></div>'+
    '<div class="scroll"><table><thead><tr><th>Source</th><th>Comment</th><th>Prediction</th><th>Toxicity</th><th>Flags</th></tr></thead><tbody>'+rows+'</tbody></table></div>'+
    '<div class="row spread space"><span class="sub">'+num(start+1)+'–'+num(stop)+' of '+num(entries.length)+'</span>'+
    '<div class="row"><button class="prev">Previous</button><button class="next">Next</button></div></div>';
  host.querySelector('.export').onclick=()=>csvDownload(id==='batchResult'?'bulk-results':'comment-history',reportRows(entries));
  const prev=host.querySelector('.prev'), next=host.querySelector('.next');
  prev.disabled=page===0; next.disabled=stop===entries.length;
  prev.onclick=()=>renderTable(id,entries,title,page-1);
  next.onclick=()=>renderTable(id,entries,title,page+1);
}
function dashboard() {
  html('summary',overview(session));
  el('resetHistory').disabled=!session.length;
  el('historyPanel').hidden=!session.length;
  if (session.length) renderTable('historyPanel',[...session].reverse(),'Check history');
  else html('historyPanel','');
}
function resetHistory() {
  session=[]; batch=[];
  el('batchResult').hidden=true;
  html('batchResult',''); set('batchStatus','');
  dashboard();
}
click('resetHistory',resetHistory);
for (const tab of root.querySelectorAll('[data-tab]')) {
  tab.onclick=()=>{
    for(const b of root.querySelectorAll('[data-tab]')) {
      b.setAttribute('aria-pressed',String(b===tab));
      el(b.dataset.tab).hidden=b!==tab;
    }
    if (tab.dataset.tab==='dashboard') dashboard();
  };
}
click('getTemplate',()=>csvDownload('sample-comments',[['Text'],['Thank you for sharing your thoughts.'],['You are an idiot and I hate you'],['I disagree, can we discuss this?']]));
el('csvFile').onchange=async e=>{
  const file=e.target.files[0];
  if (!file) return;
  e.target.value='';
  el('columnPicker').hidden=true; el('batchResult').hidden=true;
  set('batchError',''); set('batchStatus','Reading CSV…'); csv=null;
  try {
    if (file.size>10*1024*1024) throw Error('Please choose a CSV of 10 MB or less.');
    const [headers,...rows]=parseCSV(await file.text());
    if (rows.length>10000) throw Error('Split your file into groups of up to 10,000 comments.');
    html('column',headers.map((h,i)=>'<option value="'+i+'">'+esc(h.trim()||'Column '+(i+1))+'</option>').join(''));
    el('column').selectedIndex=Math.max(0,headers.findIndex(h=>/^(text|comments?|comment_text|message|content)$/i.test(h.trim())));
    csv=rows;
    set('fileInfo',file.name+' · '+num(rows.length)+' data rows');
    el('columnPicker').hidden=false;
  } catch(error) { set('batchError',error.message); }
  set('batchStatus','');
};
click('runBatch',()=>{
  if (!csv) return;
  const col=el('column').selectedIndex;
  set('batchError',''); set('batchStatus','');
  el('batchResult').hidden=true;
  batch=[];
  for (let i=0; i<csv.length; i++) {
    const text=csv[i][col].trim();
    if (text) batch.push(analyze(text,scoreText,'CSV',i+1));
  }
  if (!batch.length) { set('batchError','The selected column has no comments.'); return; }
  session.push(...batch);
  const n=counts(batch);
  set('batchStatus',num(n.total)+' checked · '+num(n.toxic)+' toxic · '+num(n.clean)+' non-toxic · '+num(n.unknown)+' unscored · '+num(csv.length-n.total)+' blanks skipped');
  el('batchResult').hidden=false;
  renderTable('batchResult',batch,'Batch results');
});

function matrix() {
  const m=model.metrics[el('matrixModel').selectedIndex].matrix;
  html('matrix','<div class="scroll"><table class="matrix"><thead><tr><th>Actual ↓</th><th>Non-Toxic</th><th>Toxic</th></tr></thead><tbody>'+
    '<tr><th>Non-Toxic</th><td>'+num(m[0][0])+'</td><td class="miss">'+num(m[0][1])+'</td></tr>'+
    '<tr><th>Toxic</th><td class="miss">'+num(m[1][0])+'</td><td>'+num(m[1][1])+'</td></tr></tbody></table></div>'+
    '<p class="sub sm">Columns show predictions. Pink cells mark mistakes.</p>');
}
el('matrixModel').onchange=matrix;
function models() {
  const total=model.training+model.testing;
  set('modelInfo','Logistic Regression · '+num(model.training)+' training comments');
  html('modelStats','<p class="sub space">'+num(total)+' labeled comments · '+num(model.toxic)+' toxic · '+num(total-model.toxic)+' non-toxic</p>'+
    '<p class="sub">All models use the same '+num(model.testing)+' test comments. Precision, recall and F1 refer to the toxic class.</p>'+
    '<div class="scroll"><table><thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>Macro F1</th></tr></thead><tbody>'+
    model.metrics.map((m,i)=>'<tr><td>'+esc(m.name)+(i===0?' <span class="badge violet">In use</span>':'')+'</td>'+
      ['accuracy','precision','recall','f1','macro'].map(k=>'<td>'+pct(m[k])+'</td>').join('')+'</tr>').join('')+
    '</tbody></table></div><p class="sub sm">Save model exports TF-IDF, Logistic Regression, category weights and the comparison scores. Loading a model starts a new history. Export your report first.</p>');
  html('matrixModel',model.metrics.map(m=>'<option>'+esc(m.name)+'</option>').join(''));
  matrix();
  const labels=[...model.categories].sort((a,b)=>b.count-a.count);
  const inactive=labels.filter(c=>!c.weights).map(c=>c.name+' ('+num(c.examples)+' positive)');
  html('categoryChart',labels.length ? labels.map(c=>bar(c.name,c.count,labels[0].count)).join('')+
    '<p class="sub space">Category models need at least five positive and five negative training examples. Rare categories can be unreliable.</p>'+
    (inactive.length?'<p class="sub sm">Skipped · '+esc(inactive.join(', '))+'</p>':'') :
    '<p class="sub space">No category labels in the training data. Only phrase rules are available for flags.</p>');
}
click('saveModel',()=>download('toxic-checker-model.json',JSON.stringify(model),'application/json'));
function useModel(spec) {
  const scorer=makeScorer(spec);
  model=spec; scoreText=scorer;
  resetHistory(); models(); onEdit();
}
el('loadModel').onchange=async e=>{
  const file=e.target.files[0];
  if(!file) return;
  e.target.value=''; set('modelError',''); set('modelStatus','');
  try {
    if(file.size>10000000) throw Error('Model file exceeds 10 MB.');
    useModel(JSON.parse(await file.text()));
    set('modelStatus','Loaded '+file.name+' · Ready to check comments.');
  } catch(error) { set('modelError','Could not open this model. Choose a JSON file exported by Save model.'); }
};
try {
  useModel(JSON.parse(document.getElementById('weights').textContent));
  html('credit','Default data · <a href="https://zenodo.org/records/2586669" target="_blank" rel="noopener noreferrer">YouToxic English</a> · Kogelnik &amp; Kern · <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener noreferrer">CC BY 4.0</a>');
  el('app').hidden=false; el('loading').hidden=true;
  el('exampleA').click();
} catch(error) {
  set('loading','Unable to initialize the checker. '+error.message);
}


})();
</script>
'''

from IPython.display import HTML, display

spec = prepare_model()
payload = json.dumps(spec, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
display(HTML(APP_HTML.replace("__MODEL__", payload)))
