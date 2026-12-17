/// Form validators. Each returns an error message, or null when valid.
class Validators {
  static String? requiredChoice(Object? value, String name) =>
      value == null ? 'Please select a $name' : null;

  static String? wholeNumber(String? value, String name) {
    final text = value?.trim() ?? '';
    if (text.isEmpty) return 'Enter $name';
    final number = int.tryParse(text);
    if (number == null) return '$name must be a whole number';
    if (number < 0) return '$name cannot be negative';
    return null;
  }

  static String? area(String? value) {
    final text = value?.trim() ?? '';
    if (text.isEmpty) return 'Enter the area';
    final number = double.tryParse(text);
    if (number == null || !number.isFinite) return 'Enter a valid number';
    if (number <= 0) return 'Area must be greater than zero';
    return null;
  }
}
