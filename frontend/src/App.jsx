
import { useEffect, useRef, useState } from "react";
import {
  Navigate,
  NavLink,
  Route,
  Routes,
  useNavigate,
} from "react-router-dom";
import {
  Activity,
  BookOpen,
  Brain,
  Camera,
  CameraOff,
  CheckCircle2,
  ChevronRight,
  Clock3,
  Home,
  LogOut,
  Menu,
  MessageCircle,
  RefreshCw,
  ShieldCheck,
  User,
  Users,
  Video,
  X,
  AlertCircle,
} from "lucide-react";

import { useAuth } from "./context/AuthContext";
import {
  learningAPI,
  profileAPI,
  conversationAPI,
  recognitionAPI,
  aiAPI,
  AI_WS_URL,
  healthAPI,
} from "./services/api";

import "./App.css";

function getErrorMessage(error, fallback = "Something went wrong.") {
  return (
    error?.response?.data?.message ||
    error?.response?.data?.error ||
    error?.message ||
    fallback
  );
}

function ProtectedRoute({ children }) {
  const { user, loading, isAuthenticated } = useAuth();

  if (loading) {
    return <div className="app-loading">Loading SignConnect AI...</div>;
  }

  return isAuthenticated && user ? children : <Navigate to="/login" replace />;
}

function AuthPage({ mode = "login" }) {
  const { login, register, isAuthenticated } = useAuth();
  const navigate = useNavigate();

  const isRegister = mode === "register";

  const [form, setForm] = useState({
    fullName: "",
    email: "",
    password: "",
  });

  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [showPassword, setShowPassword] = useState(false);

  useEffect(() => {
    if (isAuthenticated) {
      navigate("/dashboard", { replace: true });
    }
  }, [isAuthenticated, navigate]);

  function handleChange(event) {
    setForm((previous) => ({
      ...previous,
      [event.target.name]: event.target.value,
    }));
  }

  async function handleSubmit(event) {
    event.preventDefault();

    setError("");
    setMessage("");

    const email = form.email.trim();

    if (isRegister && form.fullName.trim().length < 2) {
      setError("Please enter your full name.");
      return;
    }

    if (!email || !form.password) {
      setError("Email and password are required.");
      return;
    }

    if (form.password.length < 8 || form.password.length > 72) {
      setError("Password must be between 8 and 72 characters.");
      return;
    }

    setSubmitting(true);

    try {
      if (isRegister) {
        // AuthContext expects positional arguments.
        const result = await register(
          form.fullName.trim(),
          email,
          form.password
        );

        if (result?.token) {
          navigate("/dashboard", { replace: true });
        } else {
          setMessage("Registration successful. Please sign in with your account.");
        }
      } else {
        // AuthContext expects login(email, password).
        await login(email, form.password);

        navigate("/dashboard", { replace: true });
      }
    } catch (err) {
      setError(
        err?.response?.data?.message ||
        err?.response?.data?.error ||
        (err?.response?.status === 401
          ? "Invalid email or password."
          : err?.response?.status === 403
            ? "Access denied. Please check your account credentials."
            : err?.message || "Authentication failed.")
      );
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="auth-page">
      <section className="auth-brand-panel">
        <div className="brand-lockup">
          <div className="brand-icon"><Brain size={27} /></div>
          <span>SignConnect <b>AI</b></span>
        </div>

        <div className="auth-brand-content">
          <span className="eyebrow">COMMUNICATION WITHOUT BARRIERS</span>
          <h1>Every gesture has a voice.</h1>
          <p>
            Learn sign language, practise communication and explore
            AI-powered sign recognition.
          </p>

          <div className="auth-feature-list">
            <div><BookOpen size={19} /> Interactive sign language lessons</div>
            <div><Video size={19} /> Camera-based practice workspace</div>
            <div><ShieldCheck size={19} /> Personal learning progress</div>
          </div>
        </div>

        <p className="auth-footer-note">Learn. Practise. Connect.</p>
      </section>

      <section className="auth-form-panel">
        <div className="auth-form-wrap">
          <div className="mobile-brand">
            <div className="brand-icon"><Brain size={24} /></div>
            <span>SignConnect <b>AI</b></span>
          </div>

          <span className="eyebrow">
            {isRegister ? "GET STARTED" : "WELCOME BACK"}
          </span>

          <h2>
            {isRegister ? "Create your account" : "Sign in to your account"}
          </h2>

          <p className="muted">
            {isRegister
              ? "Create an account to begin your learning journey."
              : "Enter your details to continue to SignConnect AI."}
          </p>

          {error && (
            <div className="alert alert-error">
              <AlertCircle size={18} /> {error}
            </div>
          )}

          {message && (
            <div className="alert alert-success">
              <CheckCircle2 size={18} /> {message}
            </div>
          )}

          <form onSubmit={handleSubmit} className="auth-form">
            {isRegister && (
              <label>
                Full name
                <input
                  name="fullName"
                  value={form.fullName}
                  onChange={handleChange}
                  placeholder="Enter your full name"
                  autoComplete="name"
                  required
                />
              </label>
            )}

            <label>
              Email address
              <input
                type="email"
                name="email"
                value={form.email}
                onChange={handleChange}
                placeholder="you@example.com"
                autoComplete="email"
                required
              />
            </label>

            <label>
              Password
              <div className="password-field">
                <input
                  type={showPassword ? "text" : "password"}
                  name="password"
                  value={form.password}
                  onChange={handleChange}
                  placeholder="Enter your password"
                  autoComplete={isRegister ? "new-password" : "current-password"}
                  required
                />

                <button
                  type="button"
                  className="password-toggle"
                  onClick={() => setShowPassword((value) => !value)}
                >
                  {showPassword ? "Hide" : "Show"}
                </button>
              </div>
            </label>

            <button
              className="button button-primary auth-submit"
              disabled={submitting}
            >
              {submitting
                ? "Please wait..."
                : isRegister
                  ? "Create account"
                  : "Sign in"}

              {!submitting && <ChevronRight size={18} />}
            </button>
          </form>

          <p className="auth-switch">
            {isRegister
              ? "Already have an account?"
              : "Don't have an account?"}

            <NavLink to={isRegister ? "/login" : "/register"}>
              {isRegister ? " Sign in" : " Create account"}
            </NavLink>
          </p>
        </div>
      </section>
    </main>
  );
}

// Sign Recognition has priority in the sidebar.
const navigation = [
  { label: "Overview", path: "/dashboard", icon: Home, end: true },
  { label: "Sign Recognition", path: "/dashboard/recognition", icon: Camera },
  { label: "ASL Learning", path: "/dashboard/learning", icon: BookOpen },
  { label: "Communication", path: "/dashboard/communication", icon: MessageCircle },
  { label: "Quiz Results", path: "/dashboard/quizzes", icon: CheckCircle2 },
  { label: "Recognition History", path: "/dashboard/history", icon: Clock3 },
  { label: "My Profile", path: "/dashboard/profile", icon: User },
];

function DashboardLayout() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [sidebarOpen, setSidebarOpen] = useState(false);

  function handleLogout() {
    logout();
    navigate("/login", { replace: true });
  }

  return (
    <div className="dashboard-shell">
      {sidebarOpen && (
        <button
          className="sidebar-overlay"
          aria-label="Close navigation"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
        <div className="sidebar-brand">
          <div className="brand-icon"><Brain size={24} /></div>
          <span>SignConnect <b>AI</b></span>
          <button
            className="sidebar-close"
            onClick={() => setSidebarOpen(false)}
          >
            <X size={20} />
          </button>
        </div>

        <div className="sidebar-section-label">WORKSPACE</div>

        <nav className="sidebar-nav">
          {navigation.map((item) => {
            const Icon = item.icon;

            return (
              <NavLink
                key={item.path}
                to={item.path}
                end={item.end}
                onClick={() => setSidebarOpen(false)}
                className={({ isActive }) =>
                  `nav-item ${isActive ? "nav-item-active" : ""}`
                }
              >
                <Icon size={19} />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-user">
            <div className="avatar">
              {(user?.fullName || "U").charAt(0).toUpperCase()}
            </div>

            <div className="sidebar-user-info">
              <strong>{user?.fullName || "User"}</strong>
              <span>{user?.email || "Signed in"}</span>
            </div>
          </div>

          <button className="logout-button" onClick={handleLogout}>
            <LogOut size={18} /> Sign out
          </button>
        </div>
      </aside>

      <div className="dashboard-main">
        <header className="topbar">
          <button
            className="menu-button"
            onClick={() => setSidebarOpen(true)}
          >
            <Menu size={22} />
          </button>

          <div className="topbar-title">
            SignConnect AI <span>/ Workspace</span>
          </div>

          <div className="topbar-right">
            <span className="online-indicator" />
            <span>Account active</span>
            <div className="avatar avatar-small">
              {(user?.fullName || "U").charAt(0).toUpperCase()}
            </div>
          </div>
        </header>

        <main className="page-content">
          <Routes>
            <Route index element={<Overview />} />
            <Route path="learning" element={<Learning />} />
            <Route path="quizzes" element={<QuizResults />} />
            <Route path="communication" element={<Communication />} />
            <Route path="recognition" element={<Recognition />} />
            <Route path="history" element={<RecognitionHistory />} />
            <Route path="profile" element={<Profile />} />
            <Route path="*" element={<Navigate to="/dashboard" replace />} />
          </Routes>
        </main>
      </div>
    </div>
  );
}

function PageHeading({ eyebrow, title, description, action }) {
  return (
    <div className="page-heading">
      <div>
        {eyebrow && <span className="eyebrow">{eyebrow}</span>}
        <h1>{title}</h1>
        {description && <p>{description}</p>}
      </div>
      {action}
    </div>
  );
}

function Overview() {
  const { user } = useAuth();
  const [health, setHealth] = useState("Checking");
  const [lessonCount, setLessonCount] = useState("—");
  const [historyCount, setHistoryCount] = useState("—");

  useEffect(() => {
    let active = true;

    async function loadOverview() {
      try {
        const [healthResult, lessonsResult, historyResult] =
          await Promise.allSettled([
            healthAPI.check(),
            learningAPI.getLessons(),
            recognitionAPI.getHistory(),
          ]);

        if (!active) return;

        setHealth(
          healthResult.status === "fulfilled" ? "Connected" : "Unavailable"
        );

        if (lessonsResult.status === "fulfilled") {
          const data = lessonsResult.value.data;
          const lessons = Array.isArray(data) ? data : data?.lessons || [];
          setLessonCount(lessons.length);
        }

        if (historyResult.status === "fulfilled") {
          const data = historyResult.value.data;
          const history = Array.isArray(data) ? data : data?.content || [];
          setHistoryCount(history.length);
        }
      } catch {
        if (active) setHealth("Unavailable");
      }
    }

    loadOverview();

    return () => {
      active = false;
    };
  }, []);

  return (
    <>
      <PageHeading
        eyebrow="YOUR WORKSPACE"
        title={`Welcome${user?.fullName ? `, ${user.fullName.split(" ")[0]}` : ""}!`}
        description="Continue learning and practising sign language."
      />

      <section className="welcome-banner">
        <div className="welcome-copy">
          <span className="banner-label">YOUR LEARNING JOURNEY</span>

          <h2>Sign Recognition</h2>

          <p>
            Explore camera-based American Sign Language practice.
            Prepare your hand gestures for AI-powered sign recognition.
          </p>

          <NavLink
            to="/dashboard/recognition"
            className="button button-light"
          >
            Start Recognition <ChevronRight size={18} />
          </NavLink>
        </div>

        <div className="welcome-art">
          <Brain size={104} strokeWidth={1.2} />
        </div>
      </section>

      <div className="stats-grid">
        <StatCard
          icon={BookOpen}
          label="Available lessons"
          value={lessonCount}
          tone="blue"
        />

        <StatCard
          icon={Activity}
          label="Recognition records"
          value={historyCount}
          tone="purple"
        />

        <StatCard
          icon={ShieldCheck}
          label="Backend status"
          value={health}
          tone="green"
        />
      </div>

      <section className="section-block">
        <div className="section-heading">
          <div>
            <h2>Quick access</h2>
            <p>Choose where you want to continue.</p>
          </div>
        </div>

        <div className="quick-grid">
          <QuickCard
            icon={BookOpen}
            title="ASL Learning"
            text="Study lessons and vocabulary."
            to="/dashboard/learning"
          />

          <QuickCard
            icon={MessageCircle}
            title="Communication"
            text="Create and manage conversations."
            to="/dashboard/communication"
          />

          <QuickCard
            icon={Camera}
            title="Sign Recognition"
            text="Open the camera practice workspace."
            to="/dashboard/recognition"
          />
        </div>
      </section>
    </>
  );
}

function StatCard({ icon: Icon, label, value, tone }) {
  return (
    <div className="stat-card">
      <div className={`stat-icon stat-${tone}`}>
        <Icon size={21} />
      </div>
      <div>
        <span>{label}</span>
        <strong>{value}</strong>
      </div>
    </div>
  );
}

function QuickCard({ icon: Icon, title, text, to }) {
  return (
    <NavLink to={to} className="quick-card">
      <div className="quick-card-icon">
        <Icon size={22} />
      </div>
      <h3>{title}</h3>
      <p>{text}</p>
      <span className="quick-card-link">
        Open module <ChevronRight size={16} />
      </span>
    </NavLink>
  );
}

function Learning() {
  const [lessons, setLessons] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [selected, setSelected] = useState(null);

  useEffect(() => {
    let active = true;

    learningAPI.getLessons()
      .then((response) => {
        if (!active) return;

        const data = response.data;
        setLessons(Array.isArray(data) ? data : data?.lessons || []);
      })
      .catch((err) => {
        setError(getErrorMessage(err, "Could not load lessons."));
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  return (
    <>
      <PageHeading
        eyebrow="LEARNING CENTRE"
        title="ASL Learning"
        description="Explore American Sign Language lessons and build your vocabulary."
      />

      {loading && <div className="empty-state">Loading lessons...</div>}

      {error && (
        <div className="alert alert-error">
          <AlertCircle size={18} /> {error}
        </div>
      )}

      {!loading && !error && lessons.length === 0 && (
        <div className="empty-state">No lessons are available yet.</div>
      )}

      <div className="lesson-grid">
        {lessons.map((lesson, index) => (
          <article className="lesson-card" key={lesson.id ?? index}>
            <div className="lesson-card-top">
              <div className="lesson-number">
                {String(index + 1).padStart(2, "0")}
              </div>
              <span className="pill">ASL LESSON</span>
            </div>

            <h3>{lesson.title || `Lesson ${index + 1}`}</h3>

            <p>
              {lesson.description ||
                lesson.content ||
                "Explore this American Sign Language lesson."}
            </p>

            <div className="lesson-card-footer">
              <span><BookOpen size={15} /> Learning module</span>
              <button
                className="text-button"
                onClick={() => setSelected(lesson)}
              >
                View lesson <ChevronRight size={16} />
              </button>
            </div>
          </article>
        ))}
      </div>

      {selected && (
        <div
          className="modal-backdrop"
          onClick={() => setSelected(null)}
        >
          <div
            className="modal-card"
            onClick={(event) => event.stopPropagation()}
          >
            <button
              className="modal-close"
              onClick={() => setSelected(null)}
            >
              <X size={20} />
            </button>

            <span className="eyebrow">ASL LESSON</span>
            <h2>{selected.title}</h2>

            <p>
              {selected.description ||
                selected.content ||
                "Lesson content is not available."}
            </p>

            {selected.content && selected.description && (
              <div className="lesson-content">{selected.content}</div>
            )}

            <button
              className="button button-primary"
              onClick={() => setSelected(null)}
            >
              Close lesson
            </button>
          </div>
        </div>
      )}
    </>
  );
}

function QuizResults() {
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;

    learningAPI.getQuizResults()
      .then((response) => {
        if (!active) return;

        const data = response.data;
        setResults(Array.isArray(data) ? data : data?.results || []);
      })
      .catch((err) => {
        setError(getErrorMessage(err, "Could not load quiz results."));
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  return (
    <>
      <PageHeading
        eyebrow="YOUR PROGRESS"
        title="Quiz Results"
        description="Review your previous learning assessments."
      />

      {loading && (
        <div className="empty-state">Loading quiz results...</div>
      )}

      {error && (
        <div className="alert alert-error">
          <AlertCircle size={18} /> {error}
        </div>
      )}

      {!loading && !error && results.length === 0 && (
        <div className="empty-state">
          No quiz attempts found. Complete a lesson quiz to see your results here.
        </div>
      )}

      {results.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Quiz</th>
                <th>Score</th>
                <th>Correct</th>
                <th>Status</th>
                <th>Date</th>
              </tr>
            </thead>

            <tbody>
              {results.map((result, index) => (
                <tr key={result.id ?? index}>
                  <td>
                    {result.lessonTitle ||
                      result.quizTitle ||
                      `Quiz ${index + 1}`}
                  </td>

                  <td>
                    {result.score ?? "—"}
                    {result.score != null ? "%" : ""}
                  </td>

                  <td>
                    {result.correctAnswers ?? result.correctCount ?? "—"}
                  </td>

                  <td>
                    <span className="pill">
                      {result.passed
                        ? "Passed"
                        : result.passed === false
                          ? "Not passed"
                          : "Completed"}
                    </span>
                  </td>

                  <td>
                    {result.createdAt
                      ? new Date(result.createdAt).toLocaleDateString()
                      : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

function Communication() {
  const [conversations, setConversations] = useState([]);
  const [title, setTitle] = useState("");
  const [description, setDescription] = useState("");
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  async function loadConversations() {
    try {
      const response = await conversationAPI.getAll();
      const data = response.data;

      setConversations(
        Array.isArray(data) ? data : data?.conversations || []
      );
    } catch (err) {
      setError(getErrorMessage(err, "Could not load conversations."));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadConversations();
  }, []);

  async function createConversation(event) {
    event.preventDefault();

    if (!title.trim()) return;

    setSaving(true);
    setError("");

    try {
      await conversationAPI.create({
        title: title.trim(),
        description: description.trim(),
      });

      setTitle("");
      setDescription("");

      await loadConversations();
    } catch (err) {
      setError(getErrorMessage(err, "Could not create conversation."));
    } finally {
      setSaving(false);
    }
  }

  async function endConversation(id) {
    try {
      await conversationAPI.end(id);
      await loadConversations();
    } catch (err) {
      setError(getErrorMessage(err, "Could not update conversation."));
    }
  }

  return (
    <>
      <PageHeading
        eyebrow="CONNECT"
        title="Communication"
        description="Create and manage your communication sessions."
      />

      {error && (
        <div className="alert alert-error">
          <AlertCircle size={18} /> {error}
        </div>
      )}

      <section className="content-card">
        <h2>Start a conversation</h2>

        <form className="conversation-form" onSubmit={createConversation}>
          <label>
            Conversation title
            <input
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Enter a conversation title"
              required
            />
          </label>

          <label>
            Description
            <textarea
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="Add a short description (optional)"
              rows="3"
            />
          </label>

          <button className="button button-primary" disabled={saving}>
            <MessageCircle size={17} />
            {saving ? "Creating..." : "Create conversation"}
          </button>
        </form>
      </section>

      <section className="section-block">
        <div className="section-heading">
          <div>
            <h2>Your conversations</h2>
            <p>Previously created sessions.</p>
          </div>
        </div>

        {loading ? (
          <div className="empty-state">Loading conversations...</div>
        ) : conversations.length === 0 ? (
          <div className="empty-state">
            No conversations created yet.
          </div>
        ) : (
          <div className="conversation-list">
            {conversations.map((conversation, index) => (
              <div
                className="conversation-item"
                key={conversation.id ?? index}
              >
                <div className="conversation-icon">
                  <Users size={20} />
                </div>

                <div className="conversation-info">
                  <strong>
                    {conversation.title || `Conversation ${index + 1}`}
                  </strong>
                  <span>{conversation.description || "No description"}</span>
                </div>

                <span className="pill">
                  {conversation.status || "Created"}
                </span>

                {conversation.id &&
                  conversation.status?.toLowerCase() !== "ended" && (
                    <button
                      className="text-button"
                      onClick={() => endConversation(conversation.id)}
                    >
                      End session
                    </button>
                  )}
              </div>
            ))}
          </div>
        )}
      </section>
    </>
  );
}

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

function Recognition() {
  const videoRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const streamRef = useRef(null);
  const wsRef = useRef(null);
  const timerRef = useRef(null);
  const reconnectTimerRef = useRef(null);
  const cameraActiveRef = useRef(false);
  const inFlightRef = useRef(false);
  const inFlightAtRef = useRef(0);
  const modeRef = useRef("auto");

  const [cameraActive, setCameraActive] = useState(false);
  const [cameraLoading, setCameraLoading] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const [aiHealth, setAiHealth] = useState(null);
  const [aiError, setAiError] = useState("");
  const [wsConnected, setWsConnected] = useState(false);
  const [mode, setMode] = useState("auto");
  const [predictionState, setPredictionState] = useState({
    handsDetected: false,
    activeSource: "none",
    modelName: "",
    predictions: [],
    bufferFrames: 0,
    latencyMs: null,
  });
  const [latestTopPrediction, setLatestTopPrediction] = useState(null);
  const [savingRecord, setSavingRecord] = useState(false);
  const [saveMessage, setSaveMessage] = useState("");

  useEffect(() => {
    modeRef.current = mode;
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ mode }));
    }
  }, [mode]);

  useEffect(() => {
    let active = true;
    async function checkAiServer() {
      if (wsRef.current?.readyState === WebSocket.OPEN) {
        setAiError((prev) => (prev ? "" : prev));
        return;
      }
      try {
        const res = await aiAPI.getHealth();
        if (!active) return;
        setAiHealth(res.data);
        setAiError("");
      } catch {
        if (!active || wsRef.current?.readyState === WebSocket.OPEN) return;
        setAiHealth(null);
        setAiError("Sign recognition service is currently unavailable.");
      }
    }
    checkAiServer();
    const interval = window.setInterval(checkAiServer, 8000);
    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, []);

  function clearOverlay() {
    const canvas = overlayCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  function drawHandSkeleton(handLandmarks) {
    const canvas = overlayCanvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video || !video.videoWidth || !video.videoHeight) return;

    const cwBox = video.clientWidth;
    const chBox = video.clientHeight;
    if (!cwBox || !chBox) return;

    if (canvas.width !== cwBox || canvas.height !== chBox) {
      canvas.width = cwBox;
      canvas.height = chBox;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, cwBox, chBox);

    if (!Array.isArray(handLandmarks) || handLandmarks.length === 0) return;

    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const scale = Math.max(cwBox / vw, chBox / vh);
    const offsetX = (cwBox - vw * scale) / 2;
    const offsetY = (chBox - vh * scale) / 2;

    const targetRatio = 4.0 / 3.0;
    const currRatio = vw / vh;
    let cropW = vw;
    let cropH = vh;
    let cropX = 0;
    let cropY = 0;
    if (currRatio > targetRatio + 0.02) {
      cropW = vh * targetRatio;
      cropX = (vw - cropW) / 2;
    } else if (currRatio < targetRatio - 0.02) {
      cropH = vw / targetRatio;
      cropY = (vh - cropH) / 2;
    }

    const toScreen = ([lx, ly]) => [
      offsetX + (cropX + lx * cropW) * scale,
      offsetY + (cropY + ly * cropH) * scale,
    ];

    ctx.lineWidth = 2.4;
    ctx.strokeStyle = "#00e676";
    ctx.fillStyle = "#22ff88";

    for (const hand of handLandmarks) {
      if (!Array.isArray(hand) || hand.length < 21) continue;
      const pts = hand.map(toScreen);
      ctx.beginPath();
      for (const [a, b] of HAND_CONNECTIONS) {
        ctx.moveTo(pts[a][0], pts[a][1]);
        ctx.lineTo(pts[b][0], pts[b][1]);
      }
      ctx.stroke();

      for (const [x, y] of pts) {
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  function cleanupRecognition() {
    cameraActiveRef.current = false;
    if (reconnectTimerRef.current) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    if (timerRef.current) {
      window.cancelAnimationFrame(timerRef.current);
      timerRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.onopen = null;
      wsRef.current.onmessage = null;
      wsRef.current.onerror = null;
      wsRef.current.onclose = null;
      if (wsRef.current.readyState === WebSocket.OPEN || wsRef.current.readyState === WebSocket.CONNECTING) {
        wsRef.current.close();
      }
      wsRef.current = null;
    }
    inFlightRef.current = false;
    setWsConnected(false);
    clearOverlay();
  }

  useEffect(() => {
    const timer = timerRef;
    const reconnectTimer = reconnectTimerRef;
    const ws = wsRef;
    const stream = streamRef;
    return () => {
      cameraActiveRef.current = false;
      if (reconnectTimer.current) {
        window.clearTimeout(reconnectTimer.current);
        reconnectTimer.current = null;
      }
      if (timer.current) {
        window.cancelAnimationFrame(timer.current);
        timer.current = null;
      }
      if (ws.current) {
        ws.current.onopen = null;
        ws.current.onmessage = null;
        ws.current.onerror = null;
        ws.current.onclose = null;
        if (ws.current.readyState === WebSocket.OPEN || ws.current.readyState === WebSocket.CONNECTING) {
          ws.current.close();
        }
        ws.current = null;
      }
      inFlightRef.current = false;
      if (stream.current) {
        stream.current.getTracks().forEach((track) => track.stop());
        stream.current = null;
      }
    };
  }, []);

  function startStreamingLoop() {
    if (!captureCanvasRef.current) {
      const c = document.createElement("canvas");
      c.width = 256;
      c.height = 192;
      captureCanvasRef.current = c;
    }

    const sendNextFrame = () => {
      const video = videoRef.current;
      const socket = wsRef.current;
      const capCanvas = captureCanvasRef.current;
      if (
        !video ||
        !capCanvas ||
        !socket ||
        socket.readyState !== WebSocket.OPEN ||
        inFlightRef.current ||
        video.readyState < 2 ||
        !video.videoWidth ||
        !video.videoHeight
      ) {
        return;
      }

      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const targetRatio = 4.0 / 3.0;
      const currRatio = vw / vh;
      let sw = vw;
      let sh = vh;
      let sx = 0;
      let sy = 0;
      if (currRatio > targetRatio + 0.02) {
        sw = Math.round(vh * targetRatio);
        sx = Math.floor((vw - sw) / 2);
      } else if (currRatio < targetRatio - 0.02) {
        sh = Math.round(vw / targetRatio);
        sy = Math.floor((vh - sh) / 2);
      }

      const ctx = capCanvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(video, sx, sy, sw, sh, 0, 0, 256, 192);
      inFlightRef.current = true;
      inFlightAtRef.current = performance.now();
      capCanvas.toBlob(
        (blob) => {
          if (blob && wsRef.current?.readyState === WebSocket.OPEN) {
            wsRef.current.send(blob);
          } else {
            inFlightRef.current = false;
          }
        },
        "image/jpeg",
        0.58
      );
    };

    const ws = new WebSocket(AI_WS_URL);
    wsRef.current = ws;

    ws.onopen = () => {
      setWsConnected(true);
      setAiError("");
      ws.send(JSON.stringify({ mode: modeRef.current }));
    };

    ws.onmessage = (event) => {
      try {
        setAiError((prev) => (prev ? "" : prev));
        const data = JSON.parse(event.data);
        if (data.type === "ready") {
          setAiHealth((prev) => ({
            ...prev,
            status: "ok",
            device: data.device,
            word_model: data.word_model,
            word_classes: data.word_classes,
            static_model: data.static_model,
            static_classes: data.static_classes,
          }));
          return;
        }
        if (data.type === "mode_updated" || data.error) {
          inFlightRef.current = false;
          return;
        }

        drawHandSkeleton(data.hand_landmarks);
        inFlightRef.current = false;

        const nextPreds = Array.isArray(data.predictions) ? data.predictions : [];
        if (nextPreds.length > 0) {
          setLatestTopPrediction({
            gloss: nextPreds[0].gloss,
            confidence: nextPreds[0].confidence,
            activeSource: data.active_source || "none",
          });
        }

        setPredictionState({
          handsDetected: Boolean(data.hands_detected),
          activeSource: data.active_source || "none",
          modelName: data.model_name || "",
          predictions: nextPreds,
          bufferFrames: data.buffer_frames || 0,
          latencyMs: data.latency_ms ?? null,
        });
      } catch {
        inFlightRef.current = false;
      }
    };

    ws.onerror = () => {
      inFlightRef.current = false;
      setWsConnected(false);
      setAiError("Unable to connect to the sign recognition service.");
    };

    ws.onclose = () => {
      inFlightRef.current = false;
      setWsConnected(false);
      if (cameraActiveRef.current && !reconnectTimerRef.current) {
        reconnectTimerRef.current = window.setTimeout(() => {
          reconnectTimerRef.current = null;
          if (cameraActiveRef.current) {
            startStreamingLoop();
          }
        }, 1500);
      }
    };

    const rafLoop = () => {
      if (inFlightRef.current && performance.now() - inFlightAtRef.current > 2000) {
        inFlightRef.current = false;
      }
      if (!inFlightRef.current && wsRef.current?.readyState === WebSocket.OPEN) {
        sendNextFrame();
      }
      if (wsRef.current && wsRef.current.readyState !== WebSocket.CLOSED) {
        timerRef.current = window.requestAnimationFrame(rafLoop);
      }
    };
    timerRef.current = window.requestAnimationFrame(rafLoop);
  }

  async function startCamera() {
    setCameraError("");
    setSaveMessage("");

    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError(
        "Camera access is not supported by this browser. Use a current browser and open the app through localhost or HTTPS."
      );
      return;
    }

    setCameraLoading(true);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });

      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      cameraActiveRef.current = true;
      setCameraActive(true);
      startStreamingLoop();
    } catch (error) {
      const messages = {
        NotAllowedError:
          "Camera permission was denied. Allow camera access in your browser settings and try again.",
        NotFoundError:
          "No camera was found. Connect a webcam and try again.",
        NotReadableError:
          "Your camera may already be in use by another application.",
        SecurityError:
          "Camera access is blocked by browser security settings. Use localhost or HTTPS.",
        OverconstrainedError:
          "The requested camera settings are not supported by this device.",
      };

      setCameraError(
        messages[error.name] ||
          "Unable to start the camera. Check your camera connection and browser permissions."
      );

      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      }
    } finally {
      setCameraLoading(false);
    }
  }

  function stopCamera() {
    cleanupRecognition();

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    setCameraActive(false);
    setLatestTopPrediction(null);
    setPredictionState({
      handsDetected: false,
      activeSource: "none",
      modelName: "",
      predictions: [],
      bufferFrames: 0,
      latencyMs: null,
    });
  }

  async function handleSavePrediction() {
    if (!latestTopPrediction) return;
    setSavingRecord(true);
    setSaveMessage("");
    try {
      const score = Math.min(1, Math.max(0, Number((latestTopPrediction.confidence / 100).toFixed(4))));
      await recognitionAPI.saveHistory({
        conversationId: null,
        recognizedText: latestTopPrediction.gloss,
        recognitionType: latestTopPrediction.activeSource === "static" ? "ASL_STATIC" : "ASL_WORD",
        confidenceScore: score,
        detectedLanguage: "ASL",
        modelName:
          latestTopPrediction.activeSource === "static"
            ? "ASLStaticCNNBiGRU-36"
            : "ASLCNNBiGRU-3343",
      });
      setSaveMessage(`Saved "${latestTopPrediction.gloss}" to recognition history.`);
    } catch (err) {
      setSaveMessage(getErrorMessage(err, "Could not save recognition record."));
    } finally {
      setSavingRecord(false);
    }
  }

  const serverReady = Boolean(aiHealth?.status === "ok" || wsConnected);

  return (
    <>
      <PageHeading
        eyebrow="ASL PRACTICE STUDIO"
        title="Sign Recognition"
        description="Real-time American Sign Language recognition for ASL words, letters (A-Z), and digits (0-9)."
      />

      <div className="recognition-notice">
        <div className="notice-icon">
          <Brain size={22} />
        </div>

        <div>
          <strong>ASL recognition workspace</strong>
          <p>
            {serverReady
              ? "Live sign recognition is ready for ASL words, letters (A-Z), and digits (0-9)."
              : aiError || "Preparing sign recognition workspace..."}
          </p>
        </div>
      </div>

      {cameraError && (
        <div className="alert alert-error camera-alert">
          <AlertCircle size={19} />
          <span>{cameraError}</span>
        </div>
      )}

      {cameraActive && aiError && !wsConnected && (
        <div className="alert alert-error camera-alert">
          <AlertCircle size={19} />
          <span>{aiError}</span>
        </div>
      )}

      <div className="recognition-layout">
        <section className="camera-card">
          <div className="camera-card-header">
            <div>
              <h2>Live camera</h2>
              <p>Keep your hands visible inside the frame.</p>
            </div>

            <span
              className={`camera-status ${
                cameraActive ? "camera-status-active" : ""
              }`}
            >
              <span className="status-dot" />
              {cameraActive ? "Camera active" : "Camera inactive"}
            </span>
          </div>

          <div className="camera-view">
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="camera-video-mirrored"
              aria-label="Live camera preview for ASL practice"
            />
            <canvas ref={overlayCanvasRef} className="camera-overlay" />

            {!cameraActive && (
              <div className="camera-placeholder">
                <div className="camera-placeholder-icon">
                  <Camera size={38} />
                </div>
                <strong>Your camera preview will appear here</strong>
                <span>Allow camera access when your browser asks.</span>
              </div>
            )}

            {cameraActive && (
              <>
                <span className="live-label live-label-right">
                  <span /> LIVE
                </span>

                <div className="camera-prediction-hud">
                  {predictionState.predictions.length > 0 ? (
                    predictionState.predictions.map((item, idx) => (
                      <div
                        key={`${item.gloss}-${idx}`}
                        className={`hud-line ${idx === 0 ? "hud-line-primary" : ""}`}
                      >
                        {idx + 1}. {item.gloss}: {item.confidence.toFixed(1)}%
                      </div>
                    ))
                  ) : (
                    <div className="hud-line">
                      {predictionState.handsDetected
                        ? "Buffering hand sequence..."
                        : "Show hands to predict"}
                    </div>
                  )}
                </div>
              </>
            )}
          </div>

          <div className="camera-controls">
            {!cameraActive ? (
              <button
                className="button button-primary"
                onClick={startCamera}
                disabled={cameraLoading}
              >
                {cameraLoading ? (
                  <RefreshCw className="spin" size={18} />
                ) : (
                  <Camera size={18} />
                )}

                {cameraLoading ? "Starting camera..." : "Start camera"}
              </button>
            ) : (
              <button
                className="button button-danger"
                onClick={stopCamera}
              >
                <CameraOff size={18} /> Stop camera
              </button>
            )}

            <div className="mode-pills" role="group" aria-label="Recognition mode">
              {[
                { id: "auto", label: "Auto" },
                { id: "words", label: "Words" },
                { id: "static", label: "A-Z & 0-9" },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  className={`mode-pill ${mode === opt.id ? "mode-pill-active" : ""}`}
                  onClick={() => setMode(opt.id)}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            <span className="camera-help">
              {cameraActive
                ? "Position your hands clearly in the frame."
                : "Your browser controls camera permission."}
            </span>
          </div>
        </section>

        <aside className="recognition-side">
          <section className="content-card recognition-status-card">
            <span className="eyebrow">RECOGNITION STATUS</span>

            <div className="model-status-row">
              <div className="model-status-icon">
                <Brain size={23} />
              </div>

              <div>
                <strong>AI Recognition</strong>
                <span className={serverReady ? "status-connected" : "status-pending"}>
                  {serverReady
                    ? wsConnected
                      ? "Active"
                      : "Ready"
                    : "Unavailable"}
                </span>
              </div>
            </div>

            <p>
              {serverReady
                ? "Recognizes ASL words as well as steady letters (A-Z) and digits (0-9)."
                : "Live recognition is currently unavailable."}
            </p>
          </section>

          <section className="content-card recognition-result-card">
            <span className="eyebrow">SIGN PREDICTION</span>

            {latestTopPrediction ? (
              <div className="prediction-live">
                <div className="prediction-top-row">
                  <span className="prediction-badge">
                    {latestTopPrediction.activeSource === "static"
                      ? "Letter / Digit"
                      : "ASL Word"}
                  </span>
                  <span className="prediction-confidence">
                    {latestTopPrediction.confidence.toFixed(1)}%
                  </span>
                </div>

                <strong className="prediction-gloss">{latestTopPrediction.gloss}</strong>

                <div className="prediction-bar-track">
                  <div
                    className="prediction-bar-fill"
                    style={{ width: `${Math.min(100, Math.max(2, latestTopPrediction.confidence))}%` }}
                  />
                </div>

                <button
                  type="button"
                  className="button button-primary prediction-save-btn"
                  onClick={handleSavePrediction}
                  disabled={savingRecord}
                >
                  {savingRecord ? "Saving..." : "Save to History"}
                </button>

                {saveMessage && <span className="prediction-save-note">{saveMessage}</span>}
              </div>
            ) : (
              <div className="prediction-empty">
                <Brain size={27} />
                <strong>
                  {cameraActive ? "Waiting for hand gesture" : "Start camera to predict"}
                </strong>
                <span>
                  {cameraActive
                    ? "Sign an ASL word or hold a steady letter/digit."
                    : "Your top confidence prediction will appear here."}
                </span>
              </div>
            )}
          </section>

          <section className="content-card">
            <span className="eyebrow">PRACTICE TIPS</span>

            <ul className="practice-tips">
              <li>Keep your hands inside the camera frame.</li>
              <li>Use Auto for words & steady A-Z/0-9, or lock a mode above.</li>
              <li>Keep the camera steady in a well-lit environment.</li>
              <li>Green lines appear when your hands are detected.</li>
            </ul>
          </section>
        </aside>
      </div>
    </>
  );
}

function RecognitionHistory() {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;

    recognitionAPI.getHistory()
      .then((response) => {
        if (!active) return;

        const data = response.data;
        setHistory(Array.isArray(data) ? data : data?.content || []);
      })
      .catch((err) => {
        setError(
          getErrorMessage(err, "Could not load recognition history.")
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  return (
    <>
      <PageHeading
        eyebrow="YOUR ACTIVITY"
        title="Recognition History"
        description="Review your previously saved sign recognition records."
      />

      {loading && (
        <div className="empty-state">Loading recognition history...</div>
      )}

      {error && (
        <div className="alert alert-error">
          <AlertCircle size={18} /> {error}
        </div>
      )}

      {!loading && !error && history.length === 0 && (
        <div className="empty-state">
          <div className="empty-icon">
            <Clock3 size={28} />
          </div>
          <h3>No recognition records yet</h3>
          <p>
            Recognition records will appear here when the AI model and
            history integration are available.
          </p>
        </div>
      )}

      {history.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Recognized sign</th>
                <th>Confidence</th>
                <th>Date</th>
              </tr>
            </thead>

            <tbody>
              {history.map((item, index) => (
                <tr key={item.recognitionId ?? item.id ?? index}>
                  <td>{item.recognizedText || item.recognizedSign || item.sign || "—"}</td>

                  <td>
                    {item.confidenceScore != null
                      ? `${(Number(item.confidenceScore) * 100).toFixed(1)}%`
                      : item.confidence != null
                        ? `${item.confidence}%`
                        : "—"}
                  </td>

                  <td>
                    {item.createdAt
                      ? new Date(item.createdAt).toLocaleString()
                      : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

function Profile() {
  const { user } = useAuth();

  const [form, setForm] = useState({
    fullName: user?.fullName || "",
    email: user?.email || "",
  });

  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;

    profileAPI.getProfile()
      .then((response) => {
        if (!active) return;

        const data = response.data || {};

        setForm({
          fullName: data.fullName || user?.fullName || "",
          email: data.email || user?.email || "",
        });
      })
      .catch((err) => {
        if (active) {
          setError(getErrorMessage(err, "Could not load profile."));
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [user]);

  async function saveProfile(event) {
    event.preventDefault();

    setSaving(true);
    setError("");
    setMessage("");

    try {
      await profileAPI.updateProfile({
        fullName: form.fullName.trim(),
      });

      setMessage("Profile updated successfully.");
    } catch (err) {
      setError(getErrorMessage(err, "Could not update profile."));
    } finally {
      setSaving(false);
    }
  }

  return (
    <>
      <PageHeading
        eyebrow="ACCOUNT SETTINGS"
        title="My Profile"
        description="View and update your account information."
      />

      {loading ? (
        <div className="empty-state">Loading profile...</div>
      ) : (
        <section className="content-card profile-card">
          <div className="profile-heading">
            <div className="profile-avatar">
              {(form.fullName || "U").charAt(0).toUpperCase()}
            </div>

            <div>
              <h2>{form.fullName || "Your profile"}</h2>
              <p>{form.email}</p>
            </div>
          </div>

          {message && (
            <div className="alert alert-success">
              <CheckCircle2 size={18} /> {message}
            </div>
          )}

          {error && (
            <div className="alert alert-error">
              <AlertCircle size={18} /> {error}
            </div>
          )}

          <form className="profile-form" onSubmit={saveProfile}>
            <label>
              Full name
              <input
                value={form.fullName}
                onChange={(e) =>
                  setForm((old) => ({
                    ...old,
                    fullName: e.target.value,
                  }))
                }
                required
              />
            </label>

            <label>
              Email address
              <input value={form.email} readOnly />
            </label>

            <button className="button button-primary" disabled={saving}>
              {saving ? "Saving..." : "Save changes"}
            </button>
          </form>
        </section>
      )}
    </>
  );
}

function App() {
  const { loading, isAuthenticated } = useAuth();

  if (loading) {
    return <div className="app-loading">Loading SignConnect AI...</div>;
  }

  return (
    <Routes>
      <Route
        path="/"
        element={
          <Navigate
            to={isAuthenticated ? "/dashboard" : "/login"}
            replace
          />
        }
      />

      <Route
        path="/login"
        element={<AuthPage mode="login" />}
      />

      <Route
        path="/register"
        element={<AuthPage mode="register" />}
      />

      <Route
        path="/dashboard/*"
        element={
          <ProtectedRoute>
            <DashboardLayout />
          </ProtectedRoute>
        }
      />

      <Route
        path="*"
        element={<Navigate to="/" replace />}
      />
    </Routes>
  );
}

export default App;
