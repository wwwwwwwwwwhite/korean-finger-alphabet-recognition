# Son — Korean Finger Alphabet Lab

A local-first web app for collecting Korean fingerspelling samples, training a
Random Forest classifier, and trying real-time recognition from a webcam. It
recognizes the basic Korean consonant and vowel labels, plus user-recorded
dynamic action labels. It does not translate arbitrary sentences or use
ASL/JSL label mappings.

## Important: gestures, data, and expected accuracy

The National Institute of Korean Language's [Korean Sign Language Dictionary
entry for 지문자](https://sldict.korean.go.kr/front/sign/signContentsView.do?origin_no=8087&top_category=CTE&category=&searchKeyword=%EC%A7%80%EB%AC%B8%EC%9E%90&searchCondition=&search_gubun=&museum_type=00&current_pos_index=0)
and [한글 지문자 entry](https://sldict.korean.go.kr/front/sign/signContentsView.do?origin_no=1383&top_category=CTE&category=&searchKeyword=%EC%A7%80%EB%AC%B8%EC%9E%90&searchCondition=&search_gubun=&museum_type=00&current_pos_index=1)
are linked in the Learn Letters page. They establish the Korean terminology,
but the verified entries do not provide a complete letter-by-letter pose chart
or establish which of the requested letters require movement. The app
intentionally does **not** make up pose instructions. Check an authoritative
Korean fingerspelling chart before collecting each label. If the standard
requires a moving gesture for a letter, the static 21-point frame classifier
cannot represent that temporal gesture; use Dynamic Actions with verified
examples instead.

No verified, clearly licensed Korean fingerspelling dataset or ready-to-use
model for this exact MediaPipe + scikit-learn pipeline was identified:

- The [pgu1458 Korean fingerspelling project](https://github.com/pgu1458/Korean-Sign-Language-Fingerspelling-Input-System)
  is a useful implementation reference, but its README claims are not backed by
  an included training dataset/model, the class listing has a duplicate vowel,
  and no explicit license was found. It is not bundled or treated as a
  pretrained model.
- The [Kaggle 14-consonant dataset](https://www.kaggle.com/datasets/ttr9904ewhaincom/korean-sign-language14-consonant-letters)
  is image-based and has an unknown license.
- Other reviewed resources either did not verify fingerspelling labels or use
  a different task/landmark representation.

Accordingly, this project starts with an **empty dataset and no trained
classifier**. Live predictions remain unavailable until you collect data and
train. No random or fabricated predictions are shown. The Dynamic Actions page
lets you record your own short movement clips (for example, labels such as
“안녕하세요” or “이름”) and train a separate temporal classifier. Live
Recognition can then run the static alphabet and dynamic action classifiers
side by side and add both kinds of predictions to one ordered text stream. It
recognizes only the letters and actions you have trained; it is not a pretrained
Korean Sign Language dictionary, general sentence translator, or recognizer for
unseen signs. Recognition quality depends on the quality and diversity of the
user's labeled captures.

## Features

- React + TypeScript + Vite frontend.
- MediaPipe Tasks Vision tracking in the browser. Static capture uses 21 hand
  landmarks; Dynamic Actions uses both hands and eight upper-body pose points.
  Camera video and face landmarks are not stored or uploaded.
- FastAPI backend with CSV-backed capture, category counts, sample deletion,
  custom label persistence/deletion, and CSV export.
- Landmark centering/scaling normalization, same-class near-duplicate
  rejection, and a scikit-learn Random Forest classifier.
- Training metrics: accuracy, macro precision/recall/F1, per-letter
  precision/recall/F1, and a confusion matrix.
- Independent test workflow: collect a separate set of fresh samples after
  training, then report accuracy, error rate/count, per-class recall, and a
  confusion matrix without refitting the model. Test samples are stored
  separately and same-label near-duplicates of training samples are rejected.
  The latest evaluation report is saved locally and can be downloaded as JSON;
  it is invalidated when the model or test set changes. Training and test
  samples can be downloaded separately as CSV; evaluation metrics and the
  confusion matrix can be saved as a PNG image or printed/saved to PDF.
- The evaluation uses a stratified sample-level holdout. Since capture sessions
  are not held out as groups, correlations between distinct captures can still
  make metrics optimistic; the report displays this caveat. Use varied captures
  and do not treat a small test score as a real-world guarantee.
- Real-time prediction confidence threshold and recent-frame smoothing.
  Static letters are added after at least 3 matching predictions and 350 ms of
  stability; sentence polishing starts 800 ms after the last recognized item.
  These faster settings may increase false inputs in exchange for responsiveness.
- Unified live recognition page with Both, Letters, and Actions modes. The
  alphabet and action classifiers remain independently trained, but share a
  camera view and ordered text output. The action model uses both hands plus
  shoulders, elbows, wrists, and hips from the upper-body pose.
- Automatic stable prediction input, undo, clear, and Unicode Hangul syllable
  composition (initial, medial, and final consonant), including
  sequential compound vowels such as `ㅗ+ㅏ=ㅘ`, `ㅜ+ㅓ=ㅝ`,
  `ㅜ+ㅔ=ㅞ`, and `ㅡ+ㅣ=ㅢ`.

### Recognized labels

Consonants: `ㄱ ㄴ ㄷ ㄹ ㅁ ㅂ ㅅ ㅇ ㅈ ㅊ ㅋ ㅌ ㅍ ㅎ`

Vowels: `ㅏ ㅑ ㅓ ㅕ ㅗ ㅛ ㅜ ㅠ ㅡ ㅣ ㅐ ㅔ`

Each label included in training must have at least **3 distinct accepted
samples** (two training examples plus at least one held-out example per class),
and at least two labels must be represented. Labels with no samples are not
included in training. Near-identical normalized landmarks for the same label
are rejected; move or reorient the hand between captures. This minimum is not
a promise of good accuracy.

Dynamic action labels are trained separately: record at least **3 clips for
each of at least 2 action labels**. Each clip contains 12–120 sampled frames,
with at least 12 frames where a hand is detected. Keep the signing hands,
shoulders, elbows, and wrists in view. Vary
timing, position, and performance between clips. The evaluation is a stratified
clip-level holdout, so clips recorded in the same session may still make the
score optimistic. To build a phrase such as “안녕하세요, 제
이름은 …”, record and train each word/action you want to detect, then perform
them in order; this is word-label concatenation, not linguistic translation.

## Requirements

- macOS on Apple Silicon or Intel.
- Python 3.9 or later.
- Node.js 18 or later and npm.
- Internet for initial npm/pip dependency installation and MediaPipe's browser
  WASM/model asset download. The API and captured dataset run locally.
- A webcam and a browser camera permission for `localhost`.

## Quick start (macOS)

From the project directory:

```bash
chmod +x start.sh
./start.sh
```

The script creates `.venv`, installs Python and npm dependencies if needed,
starts FastAPI and Vite, and opens `http://localhost:5173`. Press `Ctrl+C` to
stop both servers.

### Manual setup

Terminal 1 — backend:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

Terminal 2 — frontend:

```bash
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). The Vite dev server proxies
`/api` calls to `http://127.0.0.1:8000`. FastAPI's interactive API docs are at
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Typical workflow

1. Open **Data Collection**, start the camera, choose a label, and begin
   capture. Hold the verified Korean pose and vary the hand's position or
   orientation; near-duplicate samples are skipped. You may add a custom
   static gesture label from **Learn Letters**. Create a different custom label
   for each gesture category you want to distinguish. Custom labels can also be
   deleted there; deletion requires confirmation and permanently removes that
   label's samples and invalidates the trained model.
2. Use the per-letter counts to find missing or underrepresented classes.
   Review/delete bad samples and use **Export CSV** for a backup.
3. Open **Model Training** and train after at least two labels each have three
   accepted samples. Every label with captured samples must meet that minimum.
   Review the holdout scores, per-class recall, and confusion matrix.
4. Open **Independent Test**, collect fresh examples not used for training
   (aim for 30–50 examples overall, spread across the labels you want to test),
   then select **Evaluate Model**. Review accuracy, error rate/count, per-label
   recall, and the confusion matrix. Keep test examples from separate capture
   sessions; do not copy training examples into this set.
5. Open **Live Recognition**, allow camera access, and choose **Both**,
   **Letters**, or **Actions**. Both trained models run together in Both mode;
   stable letters are composed into Hangul syllables, while action labels are
   added to the same text stream. Choose separate confidence thresholds for
   letters and actions. To repeat a held letter or action, show another label
   or briefly remove your hand(s) to re-arm recognition.
6. Open **Dynamic Actions** to enter a word/action label, keep your upper body
   and signing hands in the camera view, record one complete motion per clip,
   and save it. Capture at least three varied clips each for two or more
   labels, then train the separate action model. Return to **Live Recognition**
   and choose Actions or Both; stable labels are appended alongside any
   recognized letters. Remove your hands from the frame between repeated
   identical signs to re-arm that label.

Adding or deleting samples invalidates the corresponding saved model, so
retrain before recognition. Captured alphabet landmarks are stored in
`data/dataset.csv`; the alphabet classifier is stored in
`data/random_forest.joblib`; custom alphabet labels are stored in
`data/custom_labels.json`. Independent test samples are stored separately in
`data/test_dataset.csv` and are never used for training. The latest evaluation
metrics are stored in `data/independent_test_report.json`. Dynamic clips and their
separate classifier are stored in `data/action_samples_body.json` and
`data/action_random_forest_body.joblib`. Existing single-hand action clips
remain in `data/action_samples.json` and are intentionally not used to train
the new bilateral model. These are local and ignored by Git. Back up the data
files if you want to preserve your collections.

## API overview

- `GET /api/health`
- `GET /api/labels`
- `POST /api/labels` to add a custom label
- `DELETE /api/labels?label={label}` to remove a custom label and its samples
- `GET /api/samples` and `GET /api/samples/summary`
- `POST /api/samples` with a supported label, 21 `{x,y,z}` points, and optional
  `session_id`
- `DELETE /api/samples/{sample_id}`
- `GET /api/samples/export`
- `GET /api/test-samples` and `GET /api/test-samples/summary`
- `POST /api/test-samples` with a supported label and 21 `{x,y,z}` points
- `GET /api/test-samples/export`
- `DELETE /api/test-samples/{sample_id}`
- `POST /api/evaluate` to evaluate the trained alphabet model on the independent test set
- `GET /api/evaluate/report` to retrieve the latest saved result
- `GET /api/evaluate/export` to download the latest result as JSON
- `POST /api/train`
- `POST /api/predict` with 21 `{x,y,z}` points
- `GET /api/actions/summary` and `GET /api/actions/samples`
- `POST /api/actions/samples` with a label and 12–120 sampled frames containing
  left/right hand landmarks plus eight upper-body pose landmarks (at least 12
  frames must have a detected hand)
- `DELETE /api/actions/samples/{sample_id}`
- `POST /api/actions/train`
- `POST /api/actions/predict` with a bilateral hand and upper-body frame sequence

`POST /api/train` returns `409` with per-label counts until at least two labels
with samples meet the minimum. `POST /api/predict` returns `404` until a model
has been trained. The action training endpoint similarly requires three clips
for each of at least two action labels. New action clips invalidate only the
action model; alphabet dataset changes continue to invalidate only the static
model.

The local startup script and manual backend command use Uvicorn reload mode so
backend source changes are picked up automatically. If an older server process
is already running without reload, stop it with `Ctrl+C` and restart the app
once before using newly added API routes.

## Development checks

```bash
npm run build
source .venv/bin/activate
pytest
```
