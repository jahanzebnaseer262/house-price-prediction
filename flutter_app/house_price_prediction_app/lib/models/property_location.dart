/// A city + location_grouped pair the model knows, with typical coordinates.
class PropertyLocation {
  const PropertyLocation(
    this.city,
    this.name,
    this.latitude,
    this.longitude, {
    this.approximate = false,
  });

  final String city;
  final String name;
  final double latitude;
  final double longitude;

  /// True when there are few listings or their coordinates are widely spread.
  final bool approximate;

  /// "Other" is the model's group for areas with very few listings.
  String get label => name == 'Other' ? 'Other (area not listed)' : name;
}
