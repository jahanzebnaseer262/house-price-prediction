/// The only place where the backend address is defined.
class AppConfig {
  static const String apiBaseUrl = String.fromEnvironment(
    'API_BASE_URL',
    defaultValue: 'https://straw-onlooker-zoologist.ngrok-free.dev',
  );

  static const Duration requestTimeout = Duration(seconds: 30);
  static const Duration healthTimeout = Duration(seconds: 8);
}