import 'package:flutter/foundation.dart';
import 'package:get/get.dart';

import '../services/api_service.dart';

class HomeController extends GetxController {
  final ApiService _api = ApiService(log: debugPrint);
  final isChecking = false.obs;

  /// Returns the message to show the user.
  Future<String> testConnection() async {
    isChecking.value = true;
    try {
      await _api.checkHealth();
      return 'Connected. The server is ready.';
    } on ApiException catch (e) {
      return e.message;
    } finally {
      isChecking.value = false;
    }
  }

  @override
  void onClose() {
    _api.dispose();
    super.onClose();
  }
}
