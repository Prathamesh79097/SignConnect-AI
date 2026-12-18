import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "http://localhost:8081/api",
  headers: {
    "Content-Type": "application/json",
  },
  timeout: 15000,
});

api.interceptors.request.use(
  (config) => {
    const token = sessionStorage.getItem("signconnect_token");

    if (token) {
      config.headers.Authorization = `Bearer ${token}`;
    }

    return config;
  },
  (error) => Promise.reject(error)
);

api.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response?.status === 401) {
      sessionStorage.removeItem("signconnect_token");
      sessionStorage.removeItem("signconnect_user");
      window.dispatchEvent(new Event("signconnect:unauthorized"));
    }

    return Promise.reject(error);
  }
);

export const authAPI = {
  login: (data) => api.post("/auth/login", data),
  register: (data) => api.post("/auth/register", data),
};

export const learningAPI = {
  getLessons: () => api.get("/learning/lessons"),
  getLesson: (id) => api.get(`/learning/lessons/${id}`),
  submitQuiz: (data) => api.post("/learning/quiz/submit", data),
  getQuizResults: () => api.get("/learning/quiz/results"),
};

export const profileAPI = {
  getProfile: () => api.get("/profile"),
  updateProfile: (data) => api.patch("/profile", data),
};

export const conversationAPI = {
  getAll: () => api.get("/conversations"),
  getById: (id) => api.get(`/conversations/${id}`),
  create: (data) => api.post("/conversations", data),
  end: (id) => api.patch(`/conversations/${id}/end`),
};

export const AI_SERVER_URL =
  import.meta.env.VITE_AI_SERVER_URL || "http://localhost:8765";

export const AI_WS_URL = AI_SERVER_URL.replace(/^http/, "ws") + "/ws/predict";

export const recognitionAPI = {
  getHistory: () => api.get("/recognition-history"),
  saveHistory: (data) => api.post("/recognition-history", data),
};

export const aiAPI = {
  getHealth: () => axios.get(`${AI_SERVER_URL}/health`, { timeout: 4000 }),
};

export const healthAPI = {
  check: () => api.get("/health"),
};

export default api;