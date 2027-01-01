import React from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";

interface ErrorBoundaryProps {
  children: React.ReactNode;
  title?: string;
  resetKey?: string;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, errorMessage: "" };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error?.message || String(error || "Error inesperado de renderizado"),
    };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    console.error("[ErrorBoundary] Excepción capturada en vista:", error, info.componentStack);
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps): void {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false, errorMessage: "" });
    }
  }

  private handleReset = (): void => {
    this.setState({ hasError: false, errorMessage: "" });
  };

  render(): React.ReactNode {
    if (this.state.hasError) {
      return (
        <div
          role="alert"
          style={{
            margin: "24px auto",
            maxWidth: 640,
            padding: "24px 28px",
            borderRadius: 14,
            background: "rgba(24, 24, 34, 0.92)",
            border: "1px solid rgba(248, 113, 113, 0.35)",
            color: "#e2e8f0",
            display: "flex",
            flexDirection: "column",
            gap: 12,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <AlertTriangle size={20} style={{ color: "#f87171", flexShrink: 0 }} />
            <h2 style={{ margin: 0, fontSize: 17, fontWeight: 600 }}>
              {this.props.title || "Algo salió mal en esta vista"}
            </h2>
          </div>
          <p style={{ margin: 0, fontSize: 13.5, color: "#94a3b8", lineHeight: 1.5 }}>
            La interfaz ha capturado un error para evitar que toda la aplicación quede en blanco.
            Puedes intentar recargar solo esta vista o cambiar de pestaña.
          </p>
          {this.state.errorMessage && (
            <details style={{ fontSize: 12, color: "#cbd5e1" }}>
              <summary style={{ cursor: "pointer", color: "#94a3b8" }}>Detalles técnicos</summary>
              <pre
                style={{
                  marginTop: 8,
                  padding: 10,
                  borderRadius: 8,
                  background: "rgba(15, 23, 42, 0.8)",
                  overflowX: "auto",
                  whiteSpace: "pre-wrap",
                  wordBreak: "break-word",
                }}
              >
                {this.state.errorMessage}
              </pre>
            </details>
          )}
          <div>
            <button
              type="button"
              onClick={this.handleReset}
              className="btn-secondary"
              style={{ display: "inline-flex", alignItems: "center", gap: 6 }}
            >
              <RefreshCw size={14} />
              <span>Recargar vista</span>
            </button>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}

export default ErrorBoundary;
