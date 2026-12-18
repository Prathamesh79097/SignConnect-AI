import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";
import { authAPI } from "../services/api";

const AuthContext = createContext(null);

function getSavedUser() {
  try {
    const saved = sessionStorage.getItem("signconnect_user");
    return saved ? JSON.parse(saved) : null;
  } catch {
    return null;
  }
}

export function AuthProvider({ children }) {
  const [user, setUser] = useState(getSavedUser);
  const [loading, setLoading] = useState(false);

  const saveSession = useCallback((data) => {
    if (!data?.token) {
      throw new Error("The server did not return an authentication token.");
    }

    const userData = {
      userId: data.userId,
      fullName: data.fullName,
      email: data.email,
      role: data.role || "USER",
    };

    sessionStorage.setItem("signconnect_token", data.token);
    sessionStorage.setItem("signconnect_user", JSON.stringify(userData));
    setUser(userData);
  }, []);

  const login = useCallback(
    async (email, password) => {
      setLoading(true);

      try {
        const response = await authAPI.login({ email, password });
        saveSession(response.data);
        return response.data;
      } finally {
        setLoading(false);
      }
    },
    [saveSession]
  );

  const register = useCallback(
    async (fullName, email, password) => {
      setLoading(true);

      try {
        const response = await authAPI.register({
          fullName,
          email,
          password,
        });

        if (response.data?.token) {
          saveSession(response.data);
        }

        return response.data;
      } finally {
        setLoading(false);
      }
    },
    [saveSession]
  );

  const logout = useCallback(() => {
    sessionStorage.removeItem("signconnect_token");
    sessionStorage.removeItem("signconnect_user");
    setUser(null);
  }, []);

  useEffect(() => {
    window.addEventListener("signconnect:unauthorized", logout);
    return () => window.removeEventListener("signconnect:unauthorized", logout);
  }, [logout]);

  const value = useMemo(
    () => ({
      user,
      loading,
      isAuthenticated: Boolean(
        user && sessionStorage.getItem("signconnect_token")
      ),
      login,
      register,
      logout,
    }),
    [user, loading, login, register, logout]
  );

  return (
    <AuthContext.Provider value={value}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const context = useContext(AuthContext);

  if (!context) {
    throw new Error("useAuth must be used inside AuthProvider");
  }

  return context;
}