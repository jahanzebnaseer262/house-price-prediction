import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:http/http.dart' as http;

import '../config/app_config.dart';
import '../models/prediction_response.dart';
import '../models/property_data.dart';

/// An error with a message that is safe to show to the user.
class ApiException implements Exception {
  const ApiException(this.message);

  final String message;

  @override
  String toString() => message;
}

/// All communication with the FastAPI backend. Has no UI code.
class ApiService {
  ApiService({
    http.Client? client,
    this.baseUrl = AppConfig.apiBaseUrl,
    this.log,
  }) : _client = client ?? http.Client();

  final http.Client _client;
  final String baseUrl;

  /// Receives technical details for the development console.
  final void Function(String message)? log;

  Future<PredictionResponse> predict(PropertyData data) async {
    final response = await _send(
      (base) => _client.post(
        base.resolve('/predict'),
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode(data.toJson()),
      ),
      AppConfig.requestTimeout,
    );

    try {
      return PredictionResponse.fromJson(jsonDecode(response.body));
    } on FormatException catch (e) {
      log?.call('Bad response: $e, body: ${response.body}');
      throw const ApiException('The server sent an unexpected reply.');
    }
  }

  /// Returns normally when GET /health reports a healthy server.
  Future<void> checkHealth() async {
    final response = await _send(
      (base) => _client.get(base.resolve('/health')),
      AppConfig.healthTimeout,
    );
    if (!response.body.contains('healthy')) {
      throw const ApiException('The server sent an unexpected reply.');
    }
  }

  Future<http.Response> _send(
    Future<http.Response> Function(Uri base) request,
    Duration timeout,
  ) async {
    final base = Uri.tryParse(baseUrl);
    if (baseUrl.contains('YOUR_COMPUTER_IP') ||
        base == null ||
        !base.hasScheme ||
        base.host.isEmpty) {
      throw const ApiException(
        'The server address is not set. Edit lib/config/app_config.dart.',
      );
    }

    final http.Response response;
    try {
      response = await request(base).timeout(timeout);
    } on TimeoutException catch (e) {
      log?.call('Timeout: $e');
      throw const ApiException(
        'The server took too long to reply. Check that it is running and '
        'that your phone and computer are on the same Wi-Fi.',
      );
    } on SocketException catch (e) {
      log?.call('Socket error: $e');
      throw const ApiException(_unreachable);
    } on http.ClientException catch (e) {
      log?.call('Connection error: $e');
      throw const ApiException(_unreachable);
    }

    if (response.statusCode == 200) return response;

    log?.call('HTTP ${response.statusCode}: ${response.body}');
    throw ApiException(switch (response.statusCode) {
      422 => 'The server rejected the property details. Please check them.',
      >= 500 => 'The server could not calculate a price. Please try again.',
      _ => 'Request failed (HTTP ${response.statusCode}).',
    });
  }

  static const String _unreachable =
      'Cannot reach the server. Check your Wi-Fi, the server address, and '
      'that the FastAPI server is running.';

  void dispose() => _client.close();
}
