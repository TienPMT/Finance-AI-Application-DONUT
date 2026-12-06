class AppConfig {
  static const String _apiBase = String.fromEnvironment(
    "API_BASE",
    defaultValue: "https://api.ledgermind.dev",
  );

  static const String _mlBase = String.fromEnvironment(
    "ML_BASE",
    defaultValue: "https://api.ledgermind.dev/ai",
  );

  static String get apiBaseUrl => _apiBase;
  static String get mlApiUrl => _mlBase;
  static const String apiVersion = "/api";

  static const String googleServerClientId = String.fromEnvironment(
    "GOOGLE_SERVER_CLIENT_ID",
    defaultValue: "",
  );
}
