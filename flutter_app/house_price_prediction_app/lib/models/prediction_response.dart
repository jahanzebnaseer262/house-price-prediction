/// Response body of POST /predict.
class PredictionResponse {
  const PredictionResponse({
    required this.predictedPrice,
    required this.currency,
  });

  final double predictedPrice;
  final String currency;

  /// Throws [FormatException] if the server sends something unexpected.
  factory PredictionResponse.fromJson(Object? json) {
    if (json is Map<String, dynamic>) {
      final price = json['predicted_price'];
      final currency = json['currency'];
      if (price is num && price.isFinite && price >= 0 && currency is String) {
        return PredictionResponse(
          predictedPrice: price.toDouble(),
          currency: currency,
        );
      }
    }
    throw const FormatException('Unexpected prediction response');
  }
}
