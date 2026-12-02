import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import {
  Activity,
  AlertCircle,
  ArrowDownToLine,
  Camera,
  Check,
  CircleHelp,
  Cpu,
  Database,
  FlaskConical,
  GraduationCap,
  Hand,
  LoaderCircle,
  Plus,
  Play,
  Printer,
  RotateCcw,
  Trash2,
  VideoOff,
  X,
} from "lucide-react";
import { FilesetResolver, HandLandmarker, HolisticLandmarker } from "@mediapipe/tasks-vision";
import { composeHangul } from "./hangul";
import { polishKoreanText } from "./textPolishing";

type Point = { x: number; y: number; z: number };
type ActionFrame = {
  left_hand: Point[] | null;
  right_hand: Point[] | null;
  upper_body: (Point | null)[];
};
type RecognitionEntry = { kind: "letter" | "action"; label: string };
type SampleSummary = { total: number; by_label: Record<string, number> };
type Sample = { id: string; label: string; created_at?: string };
type Prediction = { label: string; confidence: number };
type ActionSampleSummary = { total: number; by_label: Record<string, number> };
type ActionSample = { id: string; label: string; frame_count: number };
type ActionPrediction = { label: string; confidence: number };
type ActionTrainReport = {
  labels: string[];
  accuracy: number;
  per_class: ClassMetric[];
  train_size: number;
  test_size: number;
  metric_caveat: string;
};
type ClassMetric = { label: string; precision: number; recall: number; f1_score: number; support: number };
type TrainReport = {
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  labels: string[];
  per_class: ClassMetric[];
  confusion_matrix: number[][];
  train_size: number;
  test_size: number;
  metric_caveat: string;
};
type ReportExport = Pick<TrainReport, "accuracy" | "precision" | "recall" | "f1_score" | "labels" | "confusion_matrix" | "test_size">;
type IndependentTestReport = {
  evaluated_at: string;
  labels: string[];
  accuracy: number;
  error_rate: number;
  error_count: number;
  test_size: number;
  precision: number;
  recall: number;
  f1_score: number;
  per_class: ClassMetric[];
  confusion_matrix: number[][];
};

const consonants = ["ㄱ", "ㄴ", "ㄷ", "ㄹ", "ㅁ", "ㅂ", "ㅅ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"];
const vowels = ["ㅏ", "ㅑ", "ㅓ", "ㅕ", "ㅗ", "ㅛ", "ㅜ", "ㅠ", "ㅡ", "ㅣ", "ㅐ", "ㅔ"];
const letters = [...consonants, ...vowels];
const CAPTURE_INTERVAL_MS = 300;
const ACTION_CAPTURE_INTERVAL_MS = 75;
const ACTION_WINDOW_SIZE = 32;
const RECOGNITION_PAUSE_MS = 800;
const LETTER_STABILITY_MS = 350;
const UPPER_BODY_POSE_INDICES = [11, 12, 13, 14, 15, 16, 23, 24];
const connections: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];
const upperBodyConnections: [number, number][] = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
];
const API = "/api";

function composeRecognition(entries: RecognitionEntry[]): string {
  const parts: string[] = [];
  let lettersInWord: string[] = [];
  const flushLetters = () => {
    if (lettersInWord.length) {
      parts.push(composeHangul(lettersInWord));
      lettersInWord = [];
    }
  };
  for (const entry of entries) {
    if (entry.kind === "letter") lettersInWord.push(entry.label);
    else {
      flushLetters();
      parts.push(entry.label);
    }
  }
  flushLetters();
  return parts.join(" ");
}

function escapeHtml(value: string): string {
  return value.replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[character] ?? character);
}

class ApiError extends Error {
  constructor(message: string, readonly status: number, readonly code?: string) {
    super(localizeApiError(message, status, code));
  }
}

function localizeApiError(message: string, status: number, code?: string): string {
  if (code === "duplicate_sample") {
    return "비슷한 손 모양의 샘플이 이미 있습니다. 손을 움직인 뒤 다시 수집하세요.";
  }
  if (code === "insufficient_categories") {
    return "모델을 학습하려면 라벨 2개 이상에 샘플을 각각 3개 이상 수집해야 합니다.";
  }
  if (code === "insufficient_action_categories") {
    return "동작 모델을 학습하려면 동작 라벨 2개 이상에 클립을 각각 3개 이상 녹화해야 합니다.";
  }
  if (code === "empty_test_dataset") {
    return "평가하기 전에 독립 테스트 데이터를 수집하세요.";
  }
  if (code === "unknown_test_labels") {
    return "테스트 라벨 중 학습된 모델에 없는 라벨이 있습니다. 먼저 해당 라벨로 모델을 다시 학습하세요.";
  }
  const knownMessages: Record<string, string> = {
    "Unsupported label": "지원하지 않는 라벨입니다.",
    "Dataset sample not found": "데이터셋 샘플을 찾을 수 없습니다.",
    "Custom label not found": "사용자 지정 라벨을 찾을 수 없습니다.",
    "Model has not been trained": "지문자 모델을 아직 학습하지 않았습니다.",
    "Action model has not been trained": "동작 모델을 아직 학습하지 않았습니다.",
    "Action sample not found": "동작 샘플을 찾을 수 없습니다.",
    "Test sample not found": "테스트 샘플을 찾을 수 없습니다.",
    "label already exists": "이미 등록된 라벨입니다.",
    "built-in labels cannot be deleted": "기본 지문자 라벨은 삭제할 수 없습니다.",
  };
  return knownMessages[message] ?? (message === `Request failed (${status})`
    ? `요청에 실패했습니다 (${status}).`
    : message);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API}${path}`, init);
  if (!response.ok) {
    const body = await response.json().catch(() => null) as {
      detail?: string | { message?: string; code?: string };
    } | null;
    const detail = body?.detail;
    const message = typeof detail === "string" ? detail : detail?.message;
    const code = typeof detail === "object" ? detail?.code : undefined;
    throw new ApiError(message ?? `요청에 실패했습니다 (${response.status})`, response.status, code);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

function App() {
  const [page, setPage] = useState<"recognize" | "collect" | "train" | "learn" | "actions" | "test">("recognize");
  const [recognitionMode, setRecognitionMode] = useState<"both" | "alphabet" | "actions">("both");
  const [cameraOn, setCameraOn] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const [visionReady, setVisionReady] = useState(false);
  const [actionVisionReady, setActionVisionReady] = useState(false);
  const [hasHand, setHasHand] = useState(false);
  const [handCount, setHandCount] = useState(0);
  const [selected, setSelected] = useState("ㄱ");
  const [stablePrediction, setStablePrediction] = useState<Prediction | null>(null);
  const [recognitionEntries, setRecognitionEntries] = useState<RecognitionEntry[]>([]);
  const [recognitionPaused, setRecognitionPaused] = useState(false);
  const [threshold, setThreshold] = useState(0.65);
  const [summary, setSummary] = useState<SampleSummary>({ total: 0, by_label: {} });
  const [availableLabels, setAvailableLabels] = useState<string[]>(letters);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [collecting, setCollecting] = useState(false);
  const [message, setMessage] = useState("");
  const [working, setWorking] = useState(false);
  const [report, setReport] = useState<TrainReport | null>(null);
  const [testSummary, setTestSummary] = useState<SampleSummary>({ total: 0, by_label: {} });
  const [testSamples, setTestSamples] = useState<Sample[]>([]);
  const [testReport, setTestReport] = useState<IndependentTestReport | null>(null);
  const [modelReady, setModelReady] = useState(false);
  const [apiReady, setApiReady] = useState<boolean | null>(null);
  const [helpOpen, setHelpOpen] = useState(false);
  const [customLabelOpen, setCustomLabelOpen] = useState(false);
  const [customLabelDraft, setCustomLabelDraft] = useState("");
  const [savingLabel, setSavingLabel] = useState(false);
  const [labelToDelete, setLabelToDelete] = useState<string | null>(null);
  const [deletingLabel, setDeletingLabel] = useState(false);
  const [actionSummary, setActionSummary] = useState<ActionSampleSummary>({ total: 0, by_label: {} });
  const [actionSamples, setActionSamples] = useState<ActionSample[]>([]);
  const [actionLabelDraft, setActionLabelDraft] = useState("안녕하세요");
  const [actionCollecting, setActionCollecting] = useState(false);
  const [actionFrameCount, setActionFrameCount] = useState(0);
  const [savingAction, setSavingAction] = useState(false);
  const [actionModelReady, setActionModelReady] = useState(false);
  const [actionReport, setActionReport] = useState<ActionTrainReport | null>(null);
  const [actionPrediction, setActionPrediction] = useState<ActionPrediction | null>(null);
  const [actionThreshold, setActionThreshold] = useState(0.7);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const handLandmarkerRef = useRef<HandLandmarker | null>(null);
  const holisticLandmarkerRef = useRef<HolisticLandmarker | null>(null);
  const handLoadRef = useRef<Promise<void> | null>(null);
  const holisticLoadRef = useRef<Promise<void> | null>(null);
  const lastFrameRef = useRef(0);
  const lastPredictionAt = useRef(0);
  const lastCaptureAt = useRef(0);
  const captureRequestInFlight = useRef(false);
  const captureSessionId = useRef<string | null>(null);
  const lastDuplicateNoticeAt = useRef(0);
  const predictionWindow = useRef<Prediction[]>([]);
  const candidateLabel = useRef<string | null>(null);
  const candidateSince = useRef(0);
  const committedLabel = useRef<string | null>(null);
  const actionCaptureFrames = useRef<ActionFrame[]>([]);
  const actionPredictionFrames = useRef<ActionFrame[]>([]);
  const actionPredictionResults = useRef<ActionPrediction[]>([]);
  const actionPredictionInFlight = useRef(false);
  const actionPredictionGeneration = useRef(0);
  const lastActionPredictionAt = useRef(0);
  const lastActionCaptureAt = useRef(0);
  const lastActionCountUpdateAt = useRef(0);
  const committedActionLabel = useRef<string | null>(null);

  const refreshSamples = useCallback(async () => {
    try {
      const [data, list, labelData] = await Promise.all([
        request<SampleSummary>("/samples/summary"),
        request<Sample[]>("/samples"),
        request<{ labels: string[] }>("/labels"),
      ]);
      setSummary(data);
      setSamples(list);
      setAvailableLabels(labelData.labels);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "데이터를 불러오지 못했습니다.");
    }
  }, []);

  const refreshActionSamples = useCallback(async () => {
    try {
      const [summaryData, sampleList] = await Promise.all([
        request<ActionSampleSummary>("/actions/summary"),
        request<ActionSample[]>("/actions/samples"),
      ]);
      setActionSummary(summaryData);
      setActionSamples(sampleList);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "동작 데이터를 불러오지 못했습니다.");
    }
  }, []);

  const refreshTestSamples = useCallback(async () => {
    try {
      const [data, list] = await Promise.all([
        request<SampleSummary>("/test-samples/summary"),
        request<Sample[]>("/test-samples"),
      ]);
      setTestSummary(data);
      setTestSamples(list);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "테스트 데이터를 불러오지 못했습니다.");
    }
  }, []);

  const refreshTestReport = useCallback(async () => {
    try {
      setTestReport(await request<IndependentTestReport>("/evaluate/report"));
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) {
        setTestReport(null);
        return;
      }
      setMessage(error instanceof Error ? error.message : "테스트 평가 결과를 불러오지 못했습니다.");
    }
  }, []);

  useEffect(() => {
    void request<{ status: string; model_ready?: boolean; action_model_ready?: boolean }>("/health")
      .then((health) => {
        setApiReady(true);
        setModelReady(Boolean(health.model_ready));
        setActionModelReady(Boolean(health.action_model_ready));
      })
      .catch(() => setApiReady(false));
    void refreshSamples();
    void refreshActionSamples();
    void refreshTestSamples();
    void refreshTestReport();
  }, [refreshActionSamples, refreshSamples, refreshTestReport, refreshTestSamples]);

  useEffect(() => {
    if (page === "collect" || page === "train") void refreshSamples();
    if (page === "test") {
      void refreshTestSamples();
      void refreshTestReport();
    }
  }, [page, refreshSamples, refreshTestReport, refreshTestSamples]);

  useEffect(() => {
    if (page === "actions") void refreshActionSamples();
  }, [page, refreshActionSamples]);

  useEffect(() => {
    if (!recognitionEntries.length) {
      setRecognitionPaused(false);
      return;
    }
    setRecognitionPaused(false);
    const timeout = window.setTimeout(() => setRecognitionPaused(true), RECOGNITION_PAUSE_MS);
    return () => window.clearTimeout(timeout);
  }, [recognitionEntries]);

  useEffect(() => {
    predictionWindow.current = [];
    candidateLabel.current = null;
    candidateSince.current = 0;
    committedLabel.current = null;
    actionPredictionFrames.current = [];
    actionPredictionResults.current = [];
    actionPredictionGeneration.current += 1;
    committedActionLabel.current = null;
    setStablePrediction(null);
    setActionPrediction(null);
  }, [recognitionMode]);

  useEffect(() => {
    const usesHolistic = page === "actions"
      || (page === "recognize" && recognitionMode !== "alphabet");
    if (usesHolistic) return;
    actionPredictionFrames.current = [];
    actionPredictionResults.current = [];
    actionPredictionGeneration.current += 1;
    committedActionLabel.current = null;
    setActionPrediction(null);
    if (actionCollecting) {
      actionCaptureFrames.current = [];
      setActionCollecting(false);
      setActionFrameCount(0);
      setMessage("동작 페이지를 벗어나 녹화를 중지했습니다.");
    }
  }, [actionCollecting, page, recognitionMode]);

  const stopCamera = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraOn(false);
    setHasHand(false);
    setHandCount(0);
    setVisionReady(false);
    setActionVisionReady(false);
    setCollecting(false);
    predictionWindow.current = [];
    candidateLabel.current = null;
    candidateSince.current = 0;
    committedLabel.current = null;
    actionPredictionFrames.current = [];
    actionPredictionResults.current = [];
    actionPredictionGeneration.current += 1;
    actionCaptureFrames.current = [];
    committedActionLabel.current = null;
    setActionCollecting(false);
    setActionFrameCount(0);
  }, []);

  const ensureHolisticLandmarker = useCallback(async () => {
    if (holisticLandmarkerRef.current) return;
    if (!holisticLoadRef.current) {
      holisticLoadRef.current = (async () => {
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm",
        );
        holisticLandmarkerRef.current = await HolisticLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task",
            delegate: "GPU",
          },
          runningMode: "VIDEO",
          outputFaceBlendshapes: false,
          outputPoseSegmentationMasks: false,
        });
      })();
    }
    try {
      await holisticLoadRef.current;
    } catch (error) {
      holisticLoadRef.current = null;
      throw error;
    }
  }, []);

  const ensureHandLandmarker = useCallback(async () => {
    if (handLandmarkerRef.current) return;
    if (!handLoadRef.current) {
      handLoadRef.current = (async () => {
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm",
        );
        handLandmarkerRef.current = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            delegate: "GPU",
          },
          runningMode: "VIDEO",
          numHands: 1,
        });
      })();
    }
    try {
      await handLoadRef.current;
    } catch (error) {
      handLoadRef.current = null;
      throw error;
    }
  }, []);

  const startCamera = useCallback(async () => {
    setCameraError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 720 } },
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraOn(true);
    } catch (error) {
      stopCamera();
      setCameraError(error instanceof Error ? error.message : "카메라 또는 손 추적을 시작하지 못했습니다.");
    }
  }, [stopCamera]);

  useEffect(() => {
    if (!cameraOn) {
      setActionVisionReady(false);
      setVisionReady(false);
      return;
    }
    let cancelled = false;
    const loadTracking = async () => {
      try {
        if (page === "actions" || (page === "recognize" && recognitionMode !== "alphabet")) {
          if (handLandmarkerRef.current) {
            handLandmarkerRef.current.close();
            handLandmarkerRef.current = null;
            handLoadRef.current = null;
          }
          setVisionReady(false);
          await ensureHolisticLandmarker();
          if (!cancelled) setActionVisionReady(true);
        } else {
          if (holisticLandmarkerRef.current) {
            holisticLandmarkerRef.current.close();
            holisticLandmarkerRef.current = null;
            holisticLoadRef.current = null;
          }
          setActionVisionReady(false);
          await ensureHandLandmarker();
          if (!cancelled) setVisionReady(true);
        }
      } catch (error) {
      if (!cancelled) {
        stopCamera();
        setCameraError(
          error instanceof Error ? error.message : "손과 자세 추적을 시작하지 못했습니다.",
        );
      }
      }
    };
    void loadTracking();
    return () => {
      cancelled = true;
    };
  }, [cameraOn, ensureHandLandmarker, ensureHolisticLandmarker, page, recognitionMode, stopCamera]);

  useEffect(() => {
    if (!cameraOn) return;
    let frameId = 0;
    const tick = async (now: number) => {
      const video = videoRef.current;
      const handLandmarker = handLandmarkerRef.current;
      const holisticLandmarker = holisticLandmarkerRef.current;
      const canvas = canvasRef.current;
      if (!video || (!handLandmarker && !holisticLandmarker) || !canvas) {
        frameId = requestAnimationFrame(tick);
        return;
      }
      if (now - lastFrameRef.current >= 75 && video.readyState >= 2) {
        lastFrameRef.current = now;
        const usesHolistic = page === "actions"
          || (page === "recognize" && recognitionMode !== "alphabet");
        const holisticResult = usesHolistic && holisticLandmarker
          ? holisticLandmarker.detectForVideo(video, now)
          : null;
        const handResult = holisticResult || !handLandmarker
          ? null
          : handLandmarker.detectForVideo(video, now);
        const ctx = canvas.getContext("2d");
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        ctx?.clearRect(0, 0, canvas.width, canvas.height);
        const leftHand = holisticResult?.leftHandLandmarks[0] as Point[] | undefined;
        const rightHand = holisticResult?.rightHandLandmarks[0] as Point[] | undefined;
        const singleHand = handResult?.landmarks[0] as Point[] | undefined;
        const hands = [leftHand, rightHand].filter((hand): hand is Point[] => Boolean(hand));
        if (!holisticResult && singleHand) hands.push(singleHand);
        const points = holisticResult ? hands[0] : singleHand;
        const pose = holisticResult?.poseLandmarks[0] as (Point & { visibility?: number })[] | undefined;
        const actionFrame: ActionFrame = {
          left_hand: holisticResult
            ? leftHand?.map(({ x, y, z }) => ({ x, y, z })) ?? null
            : null,
          right_hand: holisticResult
            ? rightHand?.map(({ x, y, z }) => ({ x, y, z })) ?? null
            : null,
          upper_body: UPPER_BODY_POSE_INDICES.map((index) => {
            const point = pose?.[index];
            if (!point || (point.visibility !== undefined && point.visibility < 0.5)) return null;
            return { x: point.x, y: point.y, z: point.z };
          }),
        };
        const hasTrackedBody = actionFrame.upper_body.some((point) => point !== null);
        setHasHand(hands.length > 0);
        setHandCount(hands.length);
        if (ctx && (hands.length > 0 || hasTrackedBody)) {
          ctx.lineWidth = Math.max(2, canvas.width / 280);
          ctx.strokeStyle = "#80f2c3";
          ctx.fillStyle = "#ffffff";
          for (const hand of hands) {
            for (const [a, b] of connections) {
              ctx.beginPath();
              ctx.moveTo(hand[a].x * canvas.width, hand[a].y * canvas.height);
              ctx.lineTo(hand[b].x * canvas.width, hand[b].y * canvas.height);
              ctx.stroke();
            }
            for (const point of hand) {
              ctx.beginPath();
              ctx.arc(point.x * canvas.width, point.y * canvas.height, Math.max(2.5, canvas.width / 240), 0, Math.PI * 2);
              ctx.fill();
            }
          }
          if (pose) {
            ctx.strokeStyle = "#f6ca7a";
            ctx.fillStyle = "#ffe6b4";
            for (const [a, b] of upperBodyConnections) {
              const from = pose[a];
              const to = pose[b];
              if (!from || !to || (from.visibility ?? 1) < 0.5 || (to.visibility ?? 1) < 0.5) continue;
              ctx.beginPath();
              ctx.moveTo(from.x * canvas.width, from.y * canvas.height);
              ctx.lineTo(to.x * canvas.width, to.y * canvas.height);
              ctx.stroke();
            }
            for (const index of UPPER_BODY_POSE_INDICES) {
              const point = pose[index];
              if (!point || (point.visibility ?? 1) < 0.5) continue;
              ctx.beginPath();
              ctx.arc(point.x * canvas.width, point.y * canvas.height, Math.max(3, canvas.width / 220), 0, Math.PI * 2);
              ctx.fill();
            }
          }
          if (
            (page === "collect" || page === "test")
            && collecting
            && points
            && !captureRequestInFlight.current
            && now - lastCaptureAt.current >= CAPTURE_INTERVAL_MS
          ) {
            lastCaptureAt.current = now;
            captureRequestInFlight.current = true;
            const isIndependentTest = page === "test";
            void request<Sample>(isIndependentTest ? "/test-samples" : "/samples", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ label: selected, landmarks: points, session_id: captureSessionId.current }),
            }).then((sample) => {
              if (isIndependentTest) {
                setTestSamples((current) => [...current, sample]);
                setTestReport(null);
                setTestSummary((current) => ({
                  total: current.total + 1,
                  by_label: { ...current.by_label, [selected]: (current.by_label[selected] ?? 0) + 1 },
                }));
              } else {
                setSamples((current) => [...current, sample]);
                setModelReady(false);
                setReport(null);
                setSummary((current) => ({
                  total: current.total + 1,
                  by_label: { ...current.by_label, [selected]: (current.by_label[selected] ?? 0) + 1 },
                }));
              }
            }).catch((error: unknown) => {
              if (error instanceof ApiError && error.code === "duplicate_sample") {
                if (Date.now() - lastDuplicateNoticeAt.current > 3000) {
                  lastDuplicateNoticeAt.current = Date.now();
                  setMessage("비슷한 샘플은 건너뛰었습니다. 손을 움직여 다른 모양을 수집하세요.");
                }
                return;
              }
              setCollecting(false);
              setMessage(error instanceof Error ? error.message : "샘플을 저장하지 못했습니다.");
            }).finally(() => {
              captureRequestInFlight.current = false;
            });
          }
          if (
            page === "recognize"
            && recognitionMode !== "alphabet"
            && actionModelReady
            && actionVisionReady
            && !actionCollecting
            && points
            && now - lastActionCaptureAt.current >= ACTION_CAPTURE_INTERVAL_MS
          ) {
            lastActionCaptureAt.current = now;
            actionPredictionFrames.current = [
              ...actionPredictionFrames.current.slice(-(ACTION_WINDOW_SIZE - 1)),
              actionFrame,
            ];
            if (
              actionPredictionFrames.current.length >= 24
              && now - lastActionPredictionAt.current >= 600
              && !actionPredictionInFlight.current
            ) {
              lastActionPredictionAt.current = now;
              actionPredictionInFlight.current = true;
              const predictionGeneration = actionPredictionGeneration.current;
              void request<ActionPrediction>("/actions/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ frames: actionPredictionFrames.current }),
              }).then((result) => {
                if (predictionGeneration !== actionPredictionGeneration.current) return;
                actionPredictionResults.current = [
                  ...actionPredictionResults.current.slice(-2),
                  result,
                ];
                const confidenceByLabel = new Map<string, number>();
                for (const item of actionPredictionResults.current) {
                  confidenceByLabel.set(
                    item.label,
                    (confidenceByLabel.get(item.label) ?? 0) + item.confidence,
                  );
                }
                const best = [...confidenceByLabel.entries()].sort((a, b) => b[1] - a[1])[0];
                if (!best) return;
                const matching = actionPredictionResults.current.filter(
                  (item) => item.label === best[0],
                );
                const confidence = matching.reduce((total, item) => total + item.confidence, 0)
                  / matching.length;
                const stable = { label: best[0], confidence };
                setActionPrediction(stable);
                if (
                  actionPredictionResults.current.length >= 2
                  && matching.length >= 2
                  && confidence >= actionThreshold
                  && committedActionLabel.current !== stable.label
                ) {
                  setRecognitionEntries((current) => [...current, { kind: "action", label: stable.label }]);
                  committedActionLabel.current = stable.label;
                }
              }).catch((error: unknown) => {
                setActionModelReady(false);
                setMessage(error instanceof Error ? error.message : "동작 모델을 사용할 수 없습니다.");
              }).finally(() => {
                actionPredictionInFlight.current = false;
              });
            }
          }
          if (
            page === "recognize"
            && recognitionMode !== "actions"
            && modelReady
            && points
            && now - lastPredictionAt.current >= 120
          ) {
            lastPredictionAt.current = now;
            void request<Prediction>("/predict", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ landmarks: points }),
            }).then((result) => {
              predictionWindow.current = [...predictionWindow.current.slice(-6), result];
              const counts = new Map<string, number>();
              for (const item of predictionWindow.current) counts.set(item.label, (counts.get(item.label) ?? 0) + item.confidence);
              const best = [...counts.entries()].sort((a, b) => b[1] - a[1])[0];
              if (best) {
                const smoothed = predictionWindow.current.filter((item) => item.label === best[0]);
                const confidence = smoothed.reduce((total, item) => total + item.confidence, 0) / smoothed.length;
                const next = { label: best[0], confidence };
                setStablePrediction(next);
                const isStable = predictionWindow.current.length >= 4
                  && smoothed.length >= 3
                  && confidence >= threshold;
                if (!isStable) {
                  candidateLabel.current = null;
                  candidateSince.current = 0;
                  return;
                }
                if (candidateLabel.current !== next.label) {
                  candidateLabel.current = next.label;
                  candidateSince.current = now;
                }
                if (committedLabel.current && committedLabel.current !== next.label) {
                  committedLabel.current = null;
                }
                if (
                  committedLabel.current !== next.label
                  && now - candidateSince.current >= LETTER_STABILITY_MS
                ) {
                  setRecognitionEntries((current) => [...current, { kind: "letter", label: next.label }]);
                  committedLabel.current = next.label;
                }
              }
            }).catch(() => {
              setModelReady(false);
              setMessage("모델을 사용할 수 없습니다. 먼저 모델을 학습하세요.");
            });
          }
        }
        if (!points) {
          predictionWindow.current = [];
          setStablePrediction(null);
          candidateLabel.current = null;
          candidateSince.current = 0;
          committedLabel.current = null;
          if (page === "actions" || (page === "recognize" && recognitionMode !== "alphabet")) {
            if (
              actionPredictionFrames.current.length
              || actionPredictionResults.current.length
              || actionPredictionInFlight.current
            ) {
              actionPredictionFrames.current = [];
              actionPredictionResults.current = [];
              actionPredictionGeneration.current += 1;
              committedActionLabel.current = null;
              setActionPrediction(null);
            }
          }
        }
        if (
          page === "actions"
          && actionCollecting
          && actionVisionReady
          && now - lastActionCaptureAt.current >= ACTION_CAPTURE_INTERVAL_MS
          && actionCaptureFrames.current.length < 120
        ) {
          lastActionCaptureAt.current = now;
          actionCaptureFrames.current.push(actionFrame);
          if (now - lastActionCountUpdateAt.current >= 400) {
            lastActionCountUpdateAt.current = now;
            setActionFrameCount(actionCaptureFrames.current.length);
          }
        }
      }
      frameId = requestAnimationFrame(tick);
    };
    frameId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frameId);
  }, [
    actionCollecting,
    actionModelReady,
    actionVisionReady,
    actionThreshold,
    cameraOn,
    collecting,
    modelReady,
    page,
    recognitionMode,
    selected,
    threshold,
  ]);

  useEffect(() => () => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    handLandmarkerRef.current?.close();
    holisticLandmarkerRef.current?.close();
  }, []);

  const deleteSample = async (id: string) => {
    try {
      await request(`/samples/${encodeURIComponent(id)}`, { method: "DELETE" });
      setModelReady(false);
      setReport(null);
      await refreshSamples();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "샘플을 삭제하지 못했습니다.");
    }
  };

  const deleteTestSample = async (id: string) => {
    try {
      await request(`/test-samples/${encodeURIComponent(id)}`, { method: "DELETE" });
      setTestReport(null);
      await refreshTestSamples();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "테스트 샘플을 삭제하지 못했습니다.");
    }
  };

  const evaluateTestDataset = async () => {
    setWorking(true);
    setMessage("");
    try {
      const result = await request<IndependentTestReport>("/evaluate", { method: "POST" });
      setTestReport(result);
      setMessage("독립 테스트 평가를 완료했습니다.");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "독립 테스트 평가에 실패했습니다.");
    } finally {
      setWorking(false);
    }
  };

  const exportTestReport = async () => {
    try {
      const response = await fetch(`${API}/evaluate/export`);
      if (!response.ok) throw new Error(`테스트 결과 내보내기에 실패했습니다 (${response.status})`);
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "한국어_독립_테스트_결과.json";
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "테스트 결과를 내보내지 못했습니다.");
    }
  };

  const exportCsv = async () => {
    try {
      const response = await fetch(`${API}/samples/export`);
      if (!response.ok) throw new Error(`CSV 내보내기에 실패했습니다 (${response.status})`);
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "한국어_손가락문자.csv";
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "CSV를 내보내지 못했습니다.");
    }
  };

  const exportTestCsv = async () => {
    try {
      const response = await fetch(`${API}/test-samples/export`);
      if (!response.ok) throw new Error(`테스트 CSV 내보내기에 실패했습니다 (${response.status})`);
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "한국어_독립_테스트_데이터.csv";
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "테스트 데이터를 내보내지 못했습니다.");
    }
  };

  const exportReportImage = (
    report: ReportExport,
    title: string,
    filename: string,
    subtitle: string,
    extraMetrics: [string, number][] = [],
  ) => {
    const canvas = document.createElement("canvas");
    const rowHeight = 34;
    const width = 1200;
    const matrixTop = 300;
    const height = matrixTop + (report.labels.length + 2) * rowHeight + 50;
    const scale = window.devicePixelRatio || 1;
    canvas.width = width * scale;
    canvas.height = height * scale;
    const context = canvas.getContext("2d");
    if (!context) {
      setMessage("결과 이미지 캔버스를 만들 수 없습니다.");
      return;
    }

    context.scale(scale, scale);
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, width, height);
    context.fillStyle = "#20232f";
    context.font = "700 30px 'Apple SD Gothic Neo', sans-serif";
    context.fillText(title, 48, 56);
    context.fillStyle = "#777b89";
    context.font = "14px 'Apple SD Gothic Neo', sans-serif";
    context.fillText(
      subtitle,
      48,
      84,
    );

    const metrics: [string, number][] = [
      ["Accuracy", report.accuracy],
      ["Precision (macro)", report.precision],
      ["Recall (macro)", report.recall],
      ["F1-score (macro)", report.f1_score],
      ...extraMetrics,
    ];
    const metricWidth = 205;
    metrics.forEach(([label, value], index) => {
      const x = 48 + index * (metricWidth + 14);
      context.fillStyle = "#f7f6ff";
      context.fillRect(x, 115, metricWidth, 100);
      context.fillStyle = "#777b89";
      context.font = "14px sans-serif";
      context.fillText(label, x + 16, 145);
      context.fillStyle = "#5143c3";
      context.font = "700 28px sans-serif";
      context.fillText(`${(value * 100).toFixed(1)}%`, x + 16, 185);
    });
    context.fillStyle = "#20232f";
    context.font = "700 19px 'Apple SD Gothic Neo', sans-serif";
    context.fillText("혼동 행렬 · 행 = 실제, 열 = 예측", 48, 255);

    const cellWidth = Math.min(64, 820 / (report.labels.length + 1));
    const matrixLeft = 48;
    context.font = "13px 'Apple SD Gothic Neo', sans-serif";
    report.labels.forEach((label, index) => {
      context.fillStyle = "#555968";
      context.textAlign = "center";
      context.fillText(label, matrixLeft + (index + 1.5) * cellWidth, matrixTop + 20);
      context.fillText(label, matrixLeft + cellWidth / 2, matrixTop + (index + 1.5) * rowHeight);
      report.confusion_matrix[index].forEach((value, columnIndex) => {
        const x = matrixLeft + (columnIndex + 1) * cellWidth;
        const y = matrixTop + (index + 1) * rowHeight;
        context.fillStyle = value === 0 ? "#fafafd" : index === columnIndex ? "#dff7ed" : "#fff0ef";
        context.fillRect(x, y, cellWidth - 2, rowHeight - 2);
        context.fillStyle = index === columnIndex ? "#188958" : "#d35e59";
        context.fillText(String(value), x + cellWidth / 2, y + 22);
      });
    });
    context.textAlign = "left";
    canvas.toBlob((blob) => {
      if (!blob) {
        setMessage("평가 결과 이미지를 생성하지 못했습니다.");
        return;
      }
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    }, "image/png");
  };

  const printReport = (
    report: ReportExport,
    title: string,
    subtitle: string,
    extraMetrics: [string, number][] = [],
  ) => {
    const printWindow = window.open("", "_blank");
    if (!printWindow) {
      setMessage("PDF 저장 창이 차단되었습니다. 브라우저에서 팝업을 허용한 뒤 다시 시도하세요.");
      return;
    }
    const metricRows = [
      ["Accuracy", report.accuracy],
      ["Precision (macro)", report.precision],
      ["Recall (macro)", report.recall],
      ["F1-score (macro)", report.f1_score],
      ...extraMetrics,
    ].map(([label, value]) => `<tr><th>${escapeHtml(String(label))}</th><td>${(Number(value) * 100).toFixed(1)}%</td></tr>`).join("");
    const headerCells = report.labels.map((label) => `<th>${escapeHtml(label)}</th>`).join("");
    const matrixRows = report.confusion_matrix.map((row, rowIndex) => (
      `<tr><th>${escapeHtml(report.labels[rowIndex])}</th>${row.map((value, columnIndex) => (
        `<td class="${rowIndex === columnIndex ? "correct" : value ? "incorrect" : ""}">${value}</td>`
      )).join("")}</tr>`
    )).join("");
    printWindow.document.write(`<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>${escapeHtml(title)}</title><style>
      body{font-family:Arial,'Apple SD Gothic Neo',sans-serif;color:#20232f;margin:36px}
      h1{font-size:24px;margin-bottom:8px}p{color:#777b89;font-size:12px}
      table{border-collapse:collapse;margin:18px 0;width:100%}th,td{border:1px solid #dfe1e8;padding:8px;text-align:center}
      th{background:#f5f5f9}.correct{background:#dff7ed;color:#188958;font-weight:bold}
      .incorrect{background:#fff0ef;color:#d35e59}
      @media print{body{margin:12mm}h1{font-size:20px}}
    </style></head><body><h1>${escapeHtml(title)}</h1>
      <p>${escapeHtml(subtitle)}</p>
      <h2>평가 지표</h2><table>${metricRows}</table>
      <h2>혼동 행렬 · 행 = 실제, 열 = 예측</h2><table><thead><tr><th>실제 \\ 예측</th>${headerCells}</tr></thead><tbody>${matrixRows}</tbody></table>
      <script>window.onload=()=>window.print();</script></body></html>`);
    printWindow.document.close();
  };

  const exportIndependentReportImage = () => {
    if (!testReport) return;
    exportReportImage(
      testReport,
      "독립 테스트 평가 결과",
      "한국어_독립_테스트_결과.png",
      `${new Date(testReport.evaluated_at).toLocaleString("ko-KR")} · 테스트 샘플 ${testReport.test_size}개`,
      [["Error rate", testReport.error_rate]],
    );
  };

  const printIndependentReport = () => {
    if (!testReport) return;
    printReport(
      testReport,
      "독립 테스트 평가 결과",
      `${new Date(testReport.evaluated_at).toLocaleString("ko-KR")} · 테스트 샘플 ${testReport.test_size}개 · 오류 ${testReport.error_count}개`,
      [["Error rate", testReport.error_rate]],
    );
  };

  const exportTrainingReportImage = () => {
    if (!report) return;
    exportReportImage(
      report,
      "학습 모델 평가 결과",
      "한국어_학습_평가_결과.png",
      `분리된 테스트 세트 · 학습 샘플 ${report.train_size}개 / 테스트 샘플 ${report.test_size}개`,
    );
  };

  const printTrainingReport = () => {
    if (!report) return;
    printReport(
      report,
      "학습 모델 평가 결과",
      `분리된 테스트 세트 · 학습 샘플 ${report.train_size}개 / 테스트 샘플 ${report.test_size}개`,
    );
  };

  const trainModel = async () => {
    setWorking(true);
    setMessage("");
    try {
      const result = await request<TrainReport>("/train", { method: "POST" });
      setReport(result);
      setModelReady(true);
      setMessage("학습을 완료했습니다. 모델을 저장했습니다.");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "모델 학습에 실패했습니다.");
    } finally {
      setWorking(false);
    }
  };

  const startActionCapture = () => {
    if (!actionLabelDraft.trim()) {
      setMessage("동작을 녹화하기 전에 이름을 입력하세요.");
      return;
    }
    actionCaptureFrames.current = [];
    actionPredictionFrames.current = [];
    actionPredictionResults.current = [];
    lastActionCaptureAt.current = 0;
    lastActionCountUpdateAt.current = 0;
    committedActionLabel.current = null;
    setActionPrediction(null);
    setActionFrameCount(0);
    setActionCollecting(true);
  };

  const saveActionCapture = async () => {
    setActionCollecting(false);
    const frames = actionCaptureFrames.current;
    actionCaptureFrames.current = [];
    actionPredictionFrames.current = [];
    actionPredictionResults.current = [];
    setActionFrameCount(frames.length);
    if (frames.length < 12) {
      setMessage("동작을 저장하기 전에 손이 추적된 프레임을 12개 이상 녹화하세요.");
      return;
    }
    const label = actionLabelDraft.trim();
    if (!label) {
      setMessage("동작을 저장하기 전에 이름을 입력하세요.");
      return;
    }
    setSavingAction(true);
    try {
      const sample = await request<ActionSample>("/actions/samples", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label, frames }),
      });
      setActionSamples((current) => [...current, sample]);
      setActionSummary((current) => ({
        total: current.total + 1,
        by_label: { ...current.by_label, [label]: (current.by_label[label] ?? 0) + 1 },
      }));
      setActionModelReady(false);
      setActionReport(null);
      setMessage(`"${label}" 동작 클립을 저장했습니다 (${sample.frame_count}프레임).`);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "동작 클립을 저장하지 못했습니다.");
    } finally {
      setSavingAction(false);
    }
  };

  const deleteActionSample = async (id: string) => {
    try {
      await request(`/actions/samples/${encodeURIComponent(id)}`, { method: "DELETE" });
      setActionSamples((current) => current.filter((sample) => sample.id !== id));
      setActionModelReady(false);
      setActionReport(null);
      await refreshActionSamples();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "동작 클립을 삭제하지 못했습니다.");
    }
  };

  const trainActionModel = async () => {
    setWorking(true);
    setMessage("");
    try {
      const result = await request<ActionTrainReport>("/actions/train", { method: "POST" });
      setActionReport(result);
      setActionModelReady(true);
      actionPredictionFrames.current = [];
      actionPredictionResults.current = [];
      setMessage("동작 모델 학습을 완료했습니다. 동작 순서를 바꿔 인식해 보세요.");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "동작 모델 학습에 실패했습니다.");
    } finally {
      setWorking(false);
    }
  };

  const addCustomLabel = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const label = customLabelDraft.trim();
    if (!label || savingLabel) return;
    setSavingLabel(true);
    try {
      const result = await request<{ labels: string[] }>("/labels", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label }),
      });
      setAvailableLabels(result.labels);
      setSelected(label);
      setCustomLabelDraft("");
      setCustomLabelOpen(false);
      setMessage(`“${label}” 동작을 추가했습니다. 데이터 수집에서 선택해 샘플을 녹화하세요.`);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "사용자 동작을 추가하지 못했습니다.");
    } finally {
      setSavingLabel(false);
    }
  };

  const deleteCustomLabel = async () => {
    const label = labelToDelete;
    if (!label || deletingLabel) return;
    setDeletingLabel(true);
    try {
      const result = await request<{
        labels: string[];
        deleted_samples: number;
        deleted_test_samples: number;
      }>(
        `/labels?label=${encodeURIComponent(label)}`,
        { method: "DELETE" },
      );
      setAvailableLabels(result.labels);
      setSamples((current) => current.filter((sample) => sample.label !== label));
      setSummary((current) => ({
        total: current.total - (current.by_label[label] ?? 0),
        by_label: Object.fromEntries(
          Object.entries(current.by_label).filter(([currentLabel]) => currentLabel !== label),
        ),
      }));
      setSelected((current) => current === label ? letters[0] : current);
      setModelReady(false);
      setReport(null);
      setLabelToDelete(null);
      setMessage(`“${label}” 동작을 삭제했습니다. 학습 샘플 ${result.deleted_samples}개와 테스트 샘플 ${result.deleted_test_samples}개도 삭제했습니다.`);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "사용자 동작을 삭제하지 못했습니다.");
    } finally {
      setDeletingLabel(false);
    }
  };

  const customLabels = availableLabels.filter((label) => !letters.includes(label));
  const collectedClassCount = Object.values(summary.by_label).filter((count) => count > 0).length;
  const rawRecognizedText = composeRecognition(recognitionEntries);
  const recognizedText = recognitionPaused
    ? polishKoreanText(rawRecognizedText)
    : rawRecognizedText;
  const pageModelReady = page === "actions" ? actionModelReady : modelReady || (page === "recognize" && actionModelReady);
  const camera = (
    <div className="camera-shell">
      <video ref={videoRef} className={cameraOn ? "camera-video active" : "camera-video"} playsInline muted />
      <canvas ref={canvasRef} className="camera-overlay" />
      {!cameraOn && (
        <div className="camera-placeholder">
          <div className="camera-icon"><Camera size={28} /></div>
          <strong>카메라를 시작하세요</strong>
          <p>손과 상체를 추적하려면 카메라 접근을 허용하세요.</p>
        </div>
      )}
      {cameraOn && !hasHand && <div className="camera-hint"><Hand size={17} />{page === "actions" || (page === "recognize" && recognitionMode !== "alphabet") ? "수어하는 손과 상체가 화면에 나오도록 해주세요" : "손 하나를 화면에 보여주세요"}</div>}
      {cameraOn && <div className="camera-live"><i /> 실시간 · 13 FPS</div>}
      <div className="camera-controls">
        {!cameraOn
          ? <button className="button primary" onClick={() => void startCamera()}><Play size={16} /> 카메라 시작</button>
          : <button className="button dark" onClick={stopCamera}><VideoOff size={16} /> 카메라 중지</button>}
      </div>
    </div>
  );

  return (
    <div className="app">
      <header className="topbar">
        <a className="brand" href="#" onClick={(event) => event.preventDefault()}>
          <span className="brand-mark"><Hand size={19} /></span>
          <span>son<span className="brand-dot">.</span></span>
          <span className="brand-divider" />
          <span className="brand-sub">한국어 손가락 문자 연구실</span>
        </a>
        <nav className="main-nav" aria-label="주요 메뉴">
          {([
            ["recognize", "실시간 통합 인식", Activity],
            ["actions", "동작 데이터·학습", Activity],
            ["collect", "문자 데이터 수집", Database],
            ["train", "문자 모델 학습", Cpu],
            ["test", "독립 테스트 평가", FlaskConical],
            ["learn", "문자 학습 안내", GraduationCap],
          ] as const).map(([id, label, Icon]) => (
            <button key={id} className={page === id ? "nav-item selected" : "nav-item"} aria-label={label} title={label} onClick={() => setPage(id)}>
              <Icon size={16} /><span>{label}</span>
            </button>
          ))}
        </nav>
        <div className="top-actions">
          <span className={apiReady ? "api-status online" : "api-status"}><i /> {apiReady ? "서버 연결됨" : apiReady === false ? "서버 오프라인" : "연결 중"}</span>
          <button className="icon-button" aria-label="프로젝트 안내" onClick={() => setHelpOpen(true)}><CircleHelp size={19} /></button>
        </div>
      </header>

      <main className="main">
        <div className="page-heading">
          <div>
            <div className="eyebrow">{page === "actions" ? "한국 수어 · 동작 인식" : "한국 수어 · 지문자"}</div>
            <h1>{page === "recognize" ? "통합 수어 인식" : page === "actions" ? "동작 데이터 및 학습" : page === "collect" ? "지문자 데이터 수집" : page === "train" ? "지문자 모델 학습" : page === "test" ? "독립 테스트 평가" : "한글 지문자 안내"}</h1>
            <p>{page === "recognize" ? "한글 지문자와 학습한 동작을 실시간으로 인식해 하나의 문장으로 표시합니다." : page === "actions" ? "통합 인식에 사용할 동작 클립을 녹화하고 모델을 학습합니다." : page === "collect" ? "직접 라벨을 지정해 학습 데이터를 수집하세요. 기본 샘플은 포함되어 있지 않습니다." : page === "train" ? "수집한 샘플로 랜덤 포레스트 모델을 평가합니다." : page === "test" ? "학습에 사용하지 않은 새 데이터로 모델을 평가합니다." : "기본 한글 지문자 범주를 살펴보세요."}</p>
          </div>
          <div className="heading-badge"><span className={pageModelReady ? "status-dot good" : "status-dot"} />{pageModelReady ? "모델 준비됨" : "학습된 모델 없음"}</div>
        </div>

        {cameraError && <div className="alert error"><AlertCircle size={18} />{cameraError}<button onClick={() => setCameraError("")}><X size={15} /></button></div>}
        {message && <div className="toast"><span>{message}</span><button onClick={() => setMessage("")} aria-label="닫기"><X size={15} /></button></div>}

        {page === "recognize" && (
          <div className="work-grid">
            <section className="panel camera-panel">
              <div className="panel-heading">
                <div><h2>실시간 카메라</h2><p>MediaPipe 손 랜드마크 추적</p></div>
                <span className={visionReady ? "soft-tag live-tag" : "soft-tag"}><span className={visionReady ? "status-dot good" : "status-dot"} />{visionReady ? "추적 준비됨" : "카메라 꺼짐"}</span>
              </div>
              {camera}
              <div className="camera-footer">
                <span><span className={hasHand ? "tiny-check on" : "tiny-check"} />{hasHand ? `손 ${handCount}개 감지됨` : "손을 기다리는 중"}</span>
                <span>인식 기준 <b>{Math.round(threshold * 100)}%</b></span>
              </div>
            </section>
            <div className="right-column">
              <section className="panel text-panel">
                <div className="panel-heading compact"><div><h2>인식된 문장</h2><p>자동 입력 · 지문자는 한글 음절로 조합되고 동작은 단어로 추가됩니다</p></div><span className="token-count">{recognitionPaused ? "문장 다듬음" : "인식 중"} · {recognitionEntries.length}개</span></div>
                <div className={recognizedText ? "text-output has-text" : "text-output"}>
                  {recognizedText || <span className="text-placeholder">인식된 지문자와 동작이 여기에 표시됩니다…</span>}
                </div>
                <div className="text-actions">
                  <span className="unified-auto-note"><Check size={14} /> 0.8초 동안 입력이 없으면 자주 쓰는 표현을 로컬 규칙으로 다듬습니다 · 외부 전송 없음</span>
                  <button className="button secondary" onClick={() => setRecognitionEntries((current) => current.slice(0, -1))} disabled={!recognitionEntries.length}><RotateCcw size={15} /> 실행 취소</button>
                  <button className="button ghost-danger" onClick={() => setRecognitionEntries([])} disabled={!recognitionEntries.length}><Trash2 size={15} /> 지우기</button>
                </div>
              </section>

              <section className="panel recognition-panel">
                <div className="panel-heading compact">
                  <div><h2>통합 인식</h2><p>인식 모드 선택</p></div>
                  <Activity size={18} className="muted-icon" />
                </div>
                <div className="recognition-modes" role="group" aria-label="인식 모드">
                  {([
                    ["both", "전체"],
                    ["alphabet", "지문자"],
                    ["actions", "동작"],
                  ] as const).map(([mode, label]) => (
                    <button
                      key={mode}
                      className={recognitionMode === mode ? "recognition-mode selected" : "recognition-mode"}
                      onClick={() => setRecognitionMode(mode)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <div className="recognition-live-status">
                  {recognitionMode !== "actions" && <span><b>{modelReady && stablePrediction && stablePrediction.confidence >= threshold ? stablePrediction.label : "—"}</b> 지문자</span>}
                  {recognitionMode !== "alphabet" && <span><b>{actionModelReady && actionPrediction && actionPrediction.confidence >= actionThreshold ? actionPrediction.label : "—"}</b> 동작</span>}
                </div>
                <details className="recognition-settings">
                  <summary>인식 기준 및 모델 안내</summary>
                  {recognitionMode !== "actions" && <div className="prediction-meta compact-prediction-meta">
                    <span className="prediction-caption">지문자 신뢰도</span>
                    <strong>{stablePrediction ? `${Math.round(stablePrediction.confidence * 100)}%` : "--"}</strong>
                    <span className="confidence-track"><i style={{ width: `${Math.min(100, (stablePrediction?.confidence ?? 0) * 100)}%` }} /></span>
                  </div>}
                  {recognitionMode !== "actions" && <label className="threshold-control">지문자 인식 기준 <span>{Math.round(threshold * 100)}%</span>
                    <input type="range" min="0.4" max="0.95" step="0.05" value={threshold} onChange={(event) => setThreshold(Number(event.target.value))} />
                  </label>}
                  {recognitionMode !== "alphabet" && <label className="threshold-control">동작 인식 기준 <span>{Math.round(actionThreshold * 100)}%</span>
                    <input type="range" min="0.4" max="0.95" step="0.05" value={actionThreshold} onChange={(event) => setActionThreshold(Number(event.target.value))} />
                  </label>}
                  {recognitionMode !== "actions" && !modelReady && <div className="inline-note"><AlertCircle size={15} /> 지문자 샘플을 수집한 뒤 지문자 모델을 학습하세요.</div>}
                  {recognitionMode !== "alphabet" && !actionModelReady && <div className="inline-note"><AlertCircle size={15} /> 동작 라벨 2개 이상에 대해 각 3개 이상의 클립을 녹화한 뒤 동작 모델을 학습하세요.</div>}
                </details>
              </section>
            </div>
          </div>
        )}

        {page === "actions" && (
          <div className="work-grid action-work-grid">
            <section className="panel camera-panel">
              <div className="panel-heading">
                <div><h2>수어 동작 녹화</h2><p>양손과 어깨, 팔꿈치, 손목이 화면에 나오도록 해주세요</p></div>
                <span className={actionVisionReady ? "soft-tag live-tag" : "soft-tag"}><span className={actionVisionReady ? "status-dot good" : "status-dot"} />{actionVisionReady ? "추적 준비됨" : "카메라 꺼짐"}</span>
              </div>
              {camera}
              <div className="camera-footer">
                <span><span className={hasHand ? "tiny-check on" : "tiny-check"} />{hasHand ? `손 ${handCount}개 감지됨 · 상체 추적 중` : "손을 기다리는 중"}</span>
                <span>{actionCollecting ? `${actionFrameCount} / 120프레임` : "클립당 12–120프레임"}</span>
              </div>
              <div className="action-capture-controls">
                <label className="action-label-field">
                  동작 또는 단어 이름
                  <input
                    className="action-label-input"
                    value={actionLabelDraft}
                    maxLength={24}
                    onChange={(event) => setActionLabelDraft(event.target.value)}
                    disabled={actionCollecting || savingAction}
                    placeholder="예: 안녕하세요"
                  />
                </label>
                {!actionCollecting
                  ? <button className="button primary" disabled={!cameraOn || !actionVisionReady || !hasHand || savingAction} onClick={startActionCapture}><Play size={16} /> 클립 녹화</button>
                  : <button className="button danger" onClick={() => void saveActionCapture()}><Check size={16} /> 클립 저장</button>}
              </div>
              {actionCollecting && <div className="capture-notice"><i className="pulse-dot" />동작을 처음부터 끝까지 한 번 수행한 뒤 저장하세요 · 카메라 영상은 이 기기에만 유지됩니다</div>}
              <div className="action-guide">
                <AlertCircle size={15} />
                <span>단어마다 다양한 클립을 3개 이상 녹화하고, 서로 다른 단어를 2개 이상 학습하세요. 녹화한 동작만 학습하며, 학습하지 않은 수어나 문장을 자동 번역하지는 않습니다.</span>
              </div>
            </section>

            <div className="right-column">
                <section className="panel action-dataset-panel">
                  <div className="panel-heading compact">
                    <div><h2>통합 인식</h2><p>지문자와 동작이 하나의 카메라 및 텍스트 입력을 함께 사용합니다</p></div>
                    <Activity size={18} className="muted-icon" />
                  </div>
                  <div className="inline-note"><AlertCircle size={15} />실시간 통합 인식에서 ‘전체’를 선택하세요. 안정적으로 인식된 지문자는 한글 음절로 조합되고, 학습한 동작은 순서대로 추가됩니다.</div>
                  <button className="button primary action-open-recognition" onClick={() => setPage("recognize")}><Activity size={15} /> 통합 인식 열기</button>
                </section>

                <section className="panel action-dataset-panel">
                <div className="panel-heading">
                  <div><h2>동작 데이터셋</h2><p>녹화된 클립 {actionSummary.total}개 · 라벨 {Object.keys(actionSummary.by_label).length}개</p></div>
                  <button className="button primary" disabled={working || actionSummary.total < 6} onClick={() => void trainActionModel()}>
                    {working ? <><LoaderCircle size={15} className="spin" /> 학습 중…</> : <><Cpu size={15} /> 동작 학습</>}
                  </button>
                </div>
                <div className="action-count-list">
                  {Object.entries(actionSummary.by_label).map(([label, count]) => (
                    <div className="action-count-item" key={label}>
                      <span>{label}</span><b>{count} clips</b><small>{count >= 3 ? "ready" : `need ${3 - count} more`}</small>
                    </div>
                  ))}
                  {!actionSummary.total && <div className="empty-list">녹화한 동작 클립이 여기에 표시됩니다.</div>}
                </div>
                <div className="sample-list-heading"><span>최근 클립</span><button onClick={() => void refreshActionSamples()}>새로고침</button></div>
                <div className="sample-list action-sample-list">
                  {actionSamples.slice().reverse().map((sample) => (
                    <div className="sample-item" key={sample.id}>
                      <span className="sample-letter action-sample-label">{sample.label}</span>
                      <code>{sample.frame_count}프레임</code>
                      <button onClick={() => void deleteActionSample(sample.id)} aria-label={`동작 클립 ${sample.id} 삭제`}><Trash2 size={14} /></button>
                    </div>
                  ))}
                  {!actionSamples.length && <div className="empty-list">아직 녹화된 동작 클립이 없습니다.</div>}
                </div>
                {actionReport && <div className="action-report">
                  <b>클립 단위 검증 정확도: {(actionReport.accuracy * 100).toFixed(1)}%</b>
                  <span>학습 클립 {actionReport.train_size}개 / 테스트 클립 {actionReport.test_size}개 · {actionReport.metric_caveat}</span>
                </div>}
                <div className="privacy-note"><AlertCircle size={15} />손과 상체의 랜드마크만 저장하며 얼굴 랜드마크는 폐기합니다. 영상이나 음성은 업로드되지 않습니다.</div>
              </section>
            </div>
          </div>
        )}

        {page === "collect" && (
          <div className="collect-grid">
            <section className="panel camera-panel">
              <div className="panel-heading"><div><h2>샘플 수집</h2><p>문자를 선택하고 해당 손 모양을 보여준 뒤 수집하세요</p></div><span className="soft-tag">랜드마크 21개</span></div>
              {camera}
              <div className="capture-controls">
                <div><b>수집 중:</b> <span className="selected-label">{selected}</span> <span className="muted">· 샘플 {summary.by_label[selected] ?? 0}개</span></div>
                {!collecting
                  ? <button className="button primary" disabled={!cameraOn || !hasHand} onClick={() => { lastCaptureAt.current = 0; captureSessionId.current = crypto.randomUUID(); setCollecting(true); }}><Database size={16} /> 수집 시작</button>
                  : <button className="button danger" onClick={() => setCollecting(false)}><X size={16} /> 수집 중지</button>}
              </div>
              {collecting && <div className="capture-notice"><i className="pulse-dot" />300ms마다 샘플을 수집합니다 · 비슷한 손 모양은 건너뛰므로 샘플 사이에 손을 움직여 주세요</div>}
            </section>
            <section className="panel dataset-panel">
              <div className="panel-heading">
                <div><h2>학습 데이터셋</h2><p>라벨이 지정된 샘플 {summary.total}개</p></div>
                <button className="button secondary dataset-download" disabled={!summary.total} onClick={() => void exportCsv()} title="학습 데이터 CSV 다운로드">
                  <ArrowDownToLine size={15} /> 학습 데이터 CSV 다운로드
                </button>
              </div>
              <div className="letter-groups collection-picker">
                <div className="letter-row"><span className="group-label">자음</span><div className="letter-chips">{consonants.map((letter) => <button key={letter} onClick={() => setSelected(letter)} className={selected === letter ? "letter-chip selected-letter" : "letter-chip"}>{letter}<small>{summary.by_label[letter] ?? 0}</small></button>)}</div></div>
                <div className="letter-row"><span className="group-label">모음</span><div className="letter-chips">{vowels.map((letter) => <button key={letter} onClick={() => setSelected(letter)} className={selected === letter ? "letter-chip selected-letter" : "letter-chip"}>{letter}<small>{summary.by_label[letter] ?? 0}</small></button>)}</div></div>
                {customLabels.length > 0 && <div className="letter-row"><span className="group-label custom-group-label">사용자 지정</span><div className="letter-chips">{customLabels.map((label) => <button key={label} onClick={() => setSelected(label)} className={selected === label ? "letter-chip selected-letter custom-chip" : "letter-chip custom-chip"}>{label}<small>{summary.by_label[label] ?? 0}</small></button>)}</div></div>}
              </div>
              <div className="sample-list-heading"><span>최근 샘플</span><button onClick={() => void refreshSamples()}>새로고침</button></div>
              <div className="sample-list">
                {samples.slice().reverse().map((sample) => (
                  <div className="sample-item" key={sample.id}><span className="sample-letter">{sample.label}</span><code>{sample.id.slice(0, 12)}</code><button onClick={() => void deleteSample(sample.id)} aria-label={`샘플 ${sample.id} 삭제`}><Trash2 size={14} /></button></div>
                ))}
                {!samples.length && <div className="empty-list">수집한 샘플이 여기에 표시됩니다.</div>}
              </div>
              <div className="privacy-note"><AlertCircle size={15} />랜드마크 좌표만 저장하며 카메라 영상은 업로드하지 않습니다.</div>
            </section>
          </div>
        )}

        {page === "test" && (
          <div className="collect-grid">
            <section className="panel camera-panel">
              <div className="panel-heading">
                <div><h2>독립 테스트 샘플 수집</h2><p>학습에 사용하지 않은 새 촬영 데이터만 수집하세요</p></div>
                <span className="soft-tag">별도 데이터셋</span>
              </div>
              {camera}
              <div className="capture-controls">
                <div><b>테스트 라벨:</b> <span className="selected-label">{selected}</span> <span className="muted">· {testSummary.by_label[selected] ?? 0}개</span></div>
                {!collecting
                  ? <button className="button primary" disabled={!cameraOn || !hasHand} onClick={() => { lastCaptureAt.current = 0; captureSessionId.current = crypto.randomUUID(); setCollecting(true); }}><Database size={16} /> 테스트 수집</button>
                  : <button className="button danger" onClick={() => setCollecting(false)}><X size={16} /> 수집 중지</button>}
              </div>
              {collecting && <div className="capture-notice"><i className="pulse-dot" />학습 데이터와 다른 시간·환경에서 손 모양을 다시 촬영하세요. 이미 학습 데이터에 있는 유사 샘플은 제외됩니다.</div>}
              <div className="letter-groups collection-picker test-label-picker">
                <div className="letter-row"><span className="group-label">자음</span><div className="letter-chips">{consonants.map((letter) => <button key={letter} onClick={() => setSelected(letter)} className={selected === letter ? "letter-chip selected-letter" : "letter-chip"}>{letter}</button>)}</div></div>
                <div className="letter-row"><span className="group-label">모음</span><div className="letter-chips">{vowels.map((letter) => <button key={letter} onClick={() => setSelected(letter)} className={selected === letter ? "letter-chip selected-letter" : "letter-chip"}>{letter}</button>)}</div></div>
                {customLabels.length > 0 && <div className="letter-row"><span className="group-label custom-group-label">사용자 지정</span><div className="letter-chips">{customLabels.map((label) => <button key={label} onClick={() => setSelected(label)} className={selected === label ? "letter-chip selected-letter custom-chip" : "letter-chip custom-chip"}>{label}</button>)}</div></div>}
              </div>
              <div className="test-set-guidance"><AlertCircle size={15} />가능하면 전체 30–50개를 목표로 하고, 평가할 각 라벨에서 여러 번 촬영해 주세요. 테스트 데이터는 모델 학습에 사용되지 않습니다.</div>
            </section>

            <div className="right-column">
              <section className="panel dataset-panel">
                <div className="panel-heading">
                  <div><h2>독립 테스트 데이터</h2><p>총 {testSummary.total}개 · 라벨 {Object.values(testSummary.by_label).filter((count) => count > 0).length}개</p></div>
                  <div className="test-data-actions">
                    <button className="button secondary dataset-download" disabled={!summary.total} onClick={() => void exportCsv()} title="학습 데이터 CSV 다운로드"><ArrowDownToLine size={15} /> 학습 데이터</button>
                    <button className="button secondary dataset-download" disabled={!testSummary.total} onClick={() => void exportTestCsv()} title="독립 테스트 데이터 CSV 다운로드"><ArrowDownToLine size={15} /> 테스트 데이터</button>
                    <button className="button primary" disabled={!modelReady || !testSummary.total || working} onClick={() => void evaluateTestDataset()}>
                      {working ? <><LoaderCircle size={15} className="spin" /> 평가 중…</> : <><FlaskConical size={15} /> 모델 평가</>}
                    </button>
                  </div>
                </div>
                <div className="test-label-counts">
                  {Object.entries(testSummary.by_label).filter(([, count]) => count > 0).map(([label, count]) => <span key={label}><b>{label}</b> {count}개</span>)}
                  {!testSummary.total && <div className="empty-list">테스트 데이터를 수집하면 라벨별 개수가 표시됩니다.</div>}
                </div>
                <div className="sample-list-heading"><span>테스트 샘플</span><button onClick={() => void refreshTestSamples()}>새로고침</button></div>
                <div className="sample-list">
                  {testSamples.slice().reverse().map((sample) => (
                    <div className="sample-item" key={sample.id}>
                      <span className="sample-letter">{sample.label}</span>
                      <code>{sample.id.slice(0, 12)}</code>
                      <button onClick={() => void deleteTestSample(sample.id)} aria-label={`테스트 샘플 ${sample.id} 삭제`}><Trash2 size={14} /></button>
                    </div>
                  ))}
                  {!testSamples.length && <div className="empty-list">아직 테스트 샘플이 없습니다.</div>}
                </div>
                <div className="privacy-note"><AlertCircle size={15} />테스트 데이터는 학습 데이터와 별도 파일로 저장되며 모델 학습에는 포함되지 않습니다.</div>
              </section>

              {testReport ? (
                <section className="panel report-panel independent-report">
                  <div className="panel-heading">
                    <div><h2>독립 테스트 결과</h2><p>{new Date(testReport.evaluated_at).toLocaleString("ko-KR")} · 테스트 샘플 {testReport.test_size}개</p></div>
                    <div className="test-data-actions">
                      <button className="icon-button export-button" onClick={() => void exportTestReport()} title="평가 결과 JSON 다운로드" aria-label="평가 결과 JSON 다운로드"><ArrowDownToLine size={17} /></button>
                      <span className="soft-tag">별도 테스트</span>
                    </div>
                  </div>
                  <div className="independent-metrics">
                    <Metric title="정확도" value={`${(testReport.accuracy * 100).toFixed(1)}%`} note="정답 비율" />
                    <Metric title="Precision" value={`${(testReport.precision * 100).toFixed(1)}%`} note="Macro 평균" />
                    <Metric title="Recall" value={`${(testReport.recall * 100).toFixed(1)}%`} note="Macro 평균" />
                    <Metric title="F1-score" value={`${(testReport.f1_score * 100).toFixed(1)}%`} note="Macro 평균" />
                  </div>
                  <div className="test-report-error">오류율 {(testReport.error_rate * 100).toFixed(1)}% · 오분류 {testReport.error_count}개</div>
                  <h3 className="table-title">혼동 행렬 <span>행 = 실제 · 열 = 예측</span></h3>
                  <div className="matrix-wrap"><table className="matrix"><thead><tr><th></th>{testReport.labels.map((label) => <th key={label}>{label}</th>)}</tr></thead><tbody>{testReport.confusion_matrix.map((row, i) => <tr key={testReport.labels[i]}><th>{testReport.labels[i]}</th>{row.map((value, j) => <td key={j} className={value ? (i === j ? "matrix-hit" : "matrix-miss") : ""}>{value || ""}</td>)}</tr>)}</tbody></table></div>
                  <h3 className="table-title">라벨별 결과</h3>
                  <div className="table-scroll"><table><thead><tr><th>라벨</th><th>재현율</th><th>테스트 수</th></tr></thead><tbody>{testReport.per_class.map((row) => <tr key={row.label}><td className="table-letter">{row.label}</td><td>{(row.recall * 100).toFixed(1)}%</td><td>{row.support}</td></tr>)}</tbody></table></div>
                  <div className="test-result-exports">
                    <button className="button secondary" onClick={exportIndependentReportImage}><ArrowDownToLine size={15} /> 결과 이미지(PNG)</button>
                    <button className="button secondary" onClick={printIndependentReport}><Printer size={15} /> PDF로 저장</button>
                  </div>
                </section>
              ) : (
                <section className="panel empty-report">
                  <div className="empty-report-icon"><FlaskConical size={24} /></div>
                  <h2>독립 테스트 평가 전</h2>
                  <p>학습 데이터와 별도로 샘플을 수집한 뒤 모델 평가를 눌러 정확도, 오류율, 혼동 행렬을 확인하세요.</p>
                </section>
              )}
            </div>
          </div>
        )}

        {page === "train" && (
          <div className="train-layout">
            <section className="panel train-intro">
              <div className="train-icon"><Cpu size={24} /></div>
              <div><h2>랜덤 포레스트 분류기 학습</h2><p>수집한 라벨만 사용합니다. 라벨마다 샘플이 3개 이상이어야 하며, 라벨은 최소 2개가 필요합니다. 샘플은 학습 세트와 테스트 세트로 나뉩니다.</p></div>
              <button className="button primary train-button" disabled={working || summary.total === 0} onClick={() => void trainModel()}>
                {working ? <><LoaderCircle size={16} className="spin" /> 학습 중…</> : <><Play size={16} /> 모델 학습</>}
              </button>
            </section>
            <div className="metrics-grid">
              <Metric title="전체 샘플" value={summary.total.toString()} note="라벨이 지정된 데이터셋" />
              <Metric title="수집한 클래스" value={`${collectedClassCount} / ${availableLabels.length}`} note="지문자 및 사용자 지정 동작" />
              <Metric title="모델 상태" value={modelReady ? "준비됨" : "미학습"} note={modelReady ? "로컬에 저장됨" : "충분한 샘플이 필요함"} />
            </div>
            {report ? (
              <>
                <section className="panel report-panel">
                  <div className="panel-heading"><div><h2>평가 보고서</h2><p>분리된 테스트 세트 · 학습 샘플 {report.train_size}개 / 테스트 샘플 {report.test_size}개</p></div><span className="soft-tag">테스트 지표</span></div>
                  <div className="score-grid">
                    <Score label="정확도" value={report.accuracy} />
                    <Score label="정밀도" value={report.precision} />
                    <Score label="재현율" value={report.recall} />
                    <Score label="F1 점수" value={report.f1_score} />
                  </div>
                  <h3 className="table-title">클래스별 성능</h3>
                  <div className="table-scroll"><table><thead><tr><th>라벨</th><th>정밀도</th><th>재현율</th><th>F1</th><th>테스트 샘플</th></tr></thead><tbody>
                    {report.per_class.map((row) => {
                      const label = row.label;
                      return <tr key={label}><td className="table-letter">{label}</td><td>{(row.precision * 100).toFixed(1)}%</td><td>{(row.recall * 100).toFixed(1)}%</td><td>{(row.f1_score * 100).toFixed(1)}%</td><td>{row.support}</td></tr>;
                    })}
                  </tbody></table></div>
                  <div className="metric-caveat"><AlertCircle size={14} />{report.metric_caveat}</div>
                  <h3 className="table-title">혼동 행렬 <span>행 = 실제 · 열 = 예측</span></h3>
                  <div className="matrix-wrap"><table className="matrix"><thead><tr><th></th>{report.labels.map((label) => <th key={label}>{label}</th>)}</tr></thead><tbody>{report.confusion_matrix.map((row, i) => <tr key={report.labels[i]}><th>{report.labels[i]}</th>{row.map((value, j) => <td key={j} className={value ? (i === j ? "matrix-hit" : "matrix-miss") : ""}>{value || ""}</td>)}</tr>)}</tbody></table></div>
                  <div className="test-result-exports">
                    <button className="button secondary" onClick={exportTrainingReportImage}><ArrowDownToLine size={15} /> 결과 이미지(PNG)</button>
                    <button className="button secondary" onClick={printTrainingReport}><Printer size={15} /> PDF로 저장</button>
                  </div>
                </section>
              </>
            ) : (
              <section className="panel empty-report">
                <div className="empty-report-icon"><Activity size={24} /></div>
                <h2>아직 평가 결과가 없습니다</h2>
                <p>인식하려는 각 라벨의 샘플을 수집한 뒤 모델을 학습하면 분리된 테스트 데이터의 지표를 확인할 수 있습니다.</p>
              </section>
            )}
          </div>
        )}

        {page === "learn" && (
          <div className="learn-layout">
            <div className="learn-caveat">
              <AlertCircle size={18} />
              <div>
                <b>공신력 있는 한국 수어 지문자 자료를 참고하세요.</b>
                <p>국립국어원 한국수어사전에서 지문자 용어와 범주를 확인할 수 있지만, 여기에는 글자별 손 모양을 검증한 자료가 제공되지 않습니다. 손 모양을 임의로 만들거나 미국·일본 수어를 가져오지 않습니다. 샘플에 라벨을 지정하기 전에 신뢰할 수 있는 한국 수어 자료를 확인하세요.</p>
                <div className="reference-links">
                  <a href="https://sldict.korean.go.kr/front/sign/signContentsView.do?origin_no=8087&top_category=CTE&category=&searchKeyword=%EC%A7%80%EB%AC%B8%EC%9E%90&searchCondition=&search_gubun=&museum_type=00&current_pos_index=0" target="_blank" rel="noreferrer">국립국어원 한국수어사전 · 지문자</a>
                  <a href="https://sldict.korean.go.kr/front/sign/signContentsView.do?origin_no=1383&top_category=CTE&category=&searchKeyword=%EC%A7%80%EB%AC%B8%EC%9E%90&searchCondition=&search_gubun=&museum_type=00&current_pos_index=1" target="_blank" rel="noreferrer">국립국어원 사전 · 한글 지문자</a>
                </div>
              </div>
            </div>
            <section className="panel learn-panel">
              <div className="panel-heading">
                <div><h2>기본 지문자</h2><p>한국어 지문자 범주</p></div>
                <button className="button secondary add-label-button" onClick={() => setCustomLabelOpen(true)}><Plus size={15} /> 동작 추가</button>
              </div>
              <h3 className="learn-group-title">자음</h3>
              <div className="learn-grid">{consonants.map((letter, i) => <button key={letter} className={selected === letter ? "learn-card chosen" : "learn-card"} onClick={() => setSelected(letter)}><span className="learn-letter">{letter}</span><span className="learn-index">자음 {String(i + 1).padStart(2, "0")}</span><span className="learn-count">샘플 {summary.by_label[letter] ?? 0}개</span></button>)}</div>
              <h3 className="learn-group-title">모음</h3>
              <div className="learn-grid">{vowels.map((letter, i) => <button key={letter} className={selected === letter ? "learn-card chosen" : "learn-card"} onClick={() => setSelected(letter)}><span className="learn-letter">{letter}</span><span className="learn-index">모음 {String(i + 1).padStart(2, "0")}</span><span className="learn-count">샘플 {summary.by_label[letter] ?? 0}개</span></button>)}</div>
              {customLabels.length > 0 && <>
                <h3 className="learn-group-title">사용자 지정 정적 동작</h3>
                <div className="custom-label-list">{customLabels.map((label) => <div key={label} className="custom-label-item">
                  <button className="learn-card custom-learn-card" onClick={() => { setSelected(label); setPage("collect"); }}>
                    <span className="learn-letter custom-learn-letter">{label}</span>
                    <span className="learn-index">사용자 지정 동작</span>
                    <span className="learn-count">샘플 {summary.by_label[label] ?? 0}개 · 눌러서 수집</span>
                  </button>
                  <button className="custom-label-delete" aria-label={`사용자 지정 동작 ${label} 삭제`} title="동작 및 샘플 삭제" onClick={() => setLabelToDelete(label)}><Trash2 size={15} /></button>
                </div>)}</div>
              </>}
              <div className="learn-footer">공신력 있는 한국 기준 자료로 확인하기 전까지 동작 손 모양을 이곳에 표시하지 않습니다. 신뢰할 수 있는 자료를 참고한 뒤 데이터 수집 페이지에서 샘플에 라벨을 지정하세요.</div>
            </section>
          </div>
        )}

        <footer className="footer"><span>SON · 한국어 손가락 문자 연구실</span><span>로컬 우선 · 영상은 브라우저에서만 처리됩니다</span></footer>
      </main>
      {customLabelOpen && <div className="modal-backdrop" onClick={() => setCustomLabelOpen(false)}>
        <section className="help-modal custom-label-modal" role="dialog" aria-modal="true" aria-labelledby="custom-label-title" onClick={(event) => event.stopPropagation()}>
          <button className="modal-close" aria-label="닫기" onClick={() => setCustomLabelOpen(false)}><X size={18} /></button>
          <div className="train-icon"><Hand size={22} /></div>
          <h2 id="custom-label-title">사용자 동작 추가</h2>
          <p>단어나 동작 이름을 입력하세요. 학습 전에 데이터 수집 페이지에서 이 동작과 다른 라벨의 샘플을 각각 3개 이상 수집하세요.</p>
          <form onSubmit={(event) => void addCustomLabel(event)}>
            <label className="custom-label-field">단어 / 동작 이름
              <input autoFocus maxLength={24} value={customLabelDraft} onChange={(event) => setCustomLabelDraft(event.target.value)} placeholder="예: 안녕하세요" required />
            </label>
            <div className="custom-label-actions">
              <button className="button secondary" type="button" onClick={() => setCustomLabelOpen(false)}>취소</button>
              <button className="button primary" type="submit" disabled={savingLabel || !customLabelDraft.trim()}>{savingLabel ? "추가 중…" : "동작 추가"}</button>
            </div>
          </form>
        </section>
      </div>}
      {labelToDelete && <div className="modal-backdrop" onClick={() => { if (!deletingLabel) setLabelToDelete(null); }}>
        <section className="help-modal custom-label-modal" role="dialog" aria-modal="true" aria-labelledby="delete-label-title" onClick={(event) => event.stopPropagation()}>
          <button className="modal-close" aria-label="닫기" disabled={deletingLabel} onClick={() => setLabelToDelete(null)}><X size={18} /></button>
          <div className="train-icon delete-label-icon"><Trash2 size={21} /></div>
          <h2 id="delete-label-title">“{labelToDelete}” 삭제</h2>
          <p>이 사용자 동작과 수집한 샘플 {summary.by_label[labelToDelete] ?? 0}개가 영구 삭제됩니다. 학습된 모델도 초기화됩니다.</p>
          <div className="custom-label-actions">
            <button className="button secondary" disabled={deletingLabel} onClick={() => setLabelToDelete(null)}>취소</button>
            <button className="button danger" disabled={deletingLabel} onClick={() => void deleteCustomLabel()}>{deletingLabel ? "삭제 중…" : "동작 및 샘플 삭제"}</button>
          </div>
        </section>
      </div>}
      {helpOpen && <div className="modal-backdrop" onClick={() => setHelpOpen(false)}><section className="help-modal" onClick={(event) => event.stopPropagation()}><button className="modal-close" aria-label="닫기" onClick={() => setHelpOpen(false)}><X size={18} /></button><div className="train-icon"><Hand size={22} /></div><h2>Son 소개</h2><p>한국어 지문자 학습 및 연구를 위한 로컬 우선 도구입니다. 브라우저에서 손 랜드마크 21개를 감지하고 좌표만 로컬 API로 전송합니다.</p><div className="modal-note"><b>안내:</b> 사전 학습된 모델이나 기본 샘플 데이터는 포함되어 있지 않습니다. 라벨이 지정된 데이터를 수집하고 모델을 학습한 뒤 인식 기능을 사용할 수 있습니다.</div><button className="button primary" onClick={() => setHelpOpen(false)}>확인</button></section></div>}
    </div>
  );
}

function Metric({ title, value, note }: { title: string; value: string; note: string }) {
  return <div className="panel metric-card"><span>{title}</span><strong>{value}</strong><small>{note}</small></div>;
}

function Score({ label, value }: { label: string; value: number }) {
  return <div className="score-card"><span>{label}</span><strong>{(value * 100).toFixed(1)}<small>%</small></strong><div className="score-bar"><i style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} /></div></div>;
}

export default App;
