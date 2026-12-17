import 'prediction_response.dart';
import 'property_data.dart';

/// What the form passes to the result screen.
class PredictionResultArgs {
  const PredictionResultArgs({
    required this.data,
    required this.locationLabel,
    required this.result,
  });

  final PropertyData data;
  final String locationLabel;
  final PredictionResponse result;
}
