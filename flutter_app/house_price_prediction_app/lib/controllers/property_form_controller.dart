import 'package:flutter/material.dart';
import 'package:get/get.dart';

import '../config/app_routes.dart';
import '../models/prediction_result_args.dart';
import '../models/property_data.dart';
import '../models/property_location.dart';
import '../services/api_service.dart';

/// State and actions of the property form.
class PropertyFormController extends GetxController {
  PropertyFormController({ApiService? api})
    : _api = api ?? ApiService(log: debugPrint);

  final ApiService _api;

  /// Replaced on reset, which rebuilds the form with empty fields.
  final formKey = GlobalKey<FormState>().obs;

  final bedrooms = TextEditingController();
  final baths = TextEditingController();
  final area = TextEditingController();

  final propertyType = RxnString();
  final city = RxnString();
  final location = Rxn<PropertyLocation>();
  final isLoading = false.obs;

  void selectCity(String? value) {
    if (value != city.value) location.value = null;
    city.value = value;
  }

  Future<void> submit() async {
    if (isLoading.value) return;
    FocusManager.instance.primaryFocus?.unfocus();
    if (!formKey.value.currentState!.validate()) return;

    final selected = location.value!;
    final data = PropertyData(
      propertyType: propertyType.value!,
      city: city.value!,
      locationGrouped: selected.name,
      latitude: selected.latitude,
      longitude: selected.longitude,
      bedrooms: int.parse(bedrooms.text),
      baths: int.parse(baths.text),
      areaInMarla: double.parse(area.text),
    );

    isLoading.value = true;
    try {
      final response = await _api.predict(data);
      // The user may have left the form while waiting.
      if (isClosed) return;
      isLoading.value = false;
      final another = await Get.toNamed<dynamic>(
        AppRoutes.result,
        arguments: PredictionResultArgs(
          data: data,
          locationLabel: selected.label,
          result: response,
        ),
      );
      if (another == true && !isClosed) reset();
    } on ApiException catch (e) {
      _showError(e.message);
    } catch (e, stack) {
      debugPrint('Unexpected error: $e\n$stack');
      _showError('Something went wrong. Please try again.');
    }
  }

  void reset() {
    bedrooms.clear();
    baths.clear();
    area.clear();
    propertyType.value = null;
    city.value = null;
    location.value = null;
    formKey.value = GlobalKey<FormState>();
  }

  void _showError(String message) {
    if (isClosed) return;
    isLoading.value = false;
    Get.dialog<void>(
      AlertDialog(
        icon: const Icon(Icons.error_outline),
        title: const Text('Could not get a price'),
        content: Text(message),
        actions: [
          TextButton(
            onPressed: () => Get.back<void>(),
            child: const Text('OK'),
          ),
        ],
      ),
    );
  }

  @override
  void onClose() {
    _api.dispose();
    bedrooms.dispose();
    baths.dispose();
    area.dispose();
    super.onClose();
  }
}
