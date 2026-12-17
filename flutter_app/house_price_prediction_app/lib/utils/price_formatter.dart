/// Formats rupee amounts. The raw double is never modified.
class PriceFormatter {
  /// 29871905.61 -> "PKR 29,871,906"
  static String pkr(double price) {
    final digits = price.round().toString();
    final grouped = digits.replaceAllMapped(
      RegExp(r'\B(?=(\d{3})+(?!\d))'),
      (_) => ',',
    );
    return 'PKR $grouped';
  }

  /// 29871905.61 -> "2 Crore 98 Lakh 71 Thousand 906 Rupees"
  static String words(double price) {
    var rest = price.round();
    if (rest == 0) return '0 Rupees';

    final parts = <String>[];
    for (final (size, name) in const [
      (10000000, 'Crore'),
      (100000, 'Lakh'),
      (1000, 'Thousand'),
    ]) {
      if (rest >= size) {
        parts.add('${rest ~/ size} $name');
        rest %= size;
      }
    }
    if (rest > 0) parts.add('$rest');
    return '${parts.join(' ')} Rupees';
  }

  /// Short form such as "2.99 Crore" or "45.00 Lakh"; null below 1 Lakh.
  static String? short(double price) {
    final rupees = price.round();
    // 99.995 Lakh and above would print as "100.00 Lakh".
    if (rupees >= 9999500) {
      return '${(rupees / 10000000).toStringAsFixed(2)} Crore';
    }
    if (rupees >= 100000) {
      return '${(rupees / 100000).toStringAsFixed(2)} Lakh';
    }
    return null;
  }
}
