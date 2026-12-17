/// Request body for POST /predict. Keys must match the FastAPI PropertyData.
class PropertyData {
  const PropertyData({
    required this.propertyType,
    required this.city,
    required this.locationGrouped,
    required this.latitude,
    required this.longitude,
    required this.bedrooms,
    required this.baths,
    required this.areaInMarla,
  });

  final String propertyType;
  final String city;
  final String locationGrouped;
  final double latitude;
  final double longitude;
  final int bedrooms;
  final int baths;
  final double areaInMarla;

  Map<String, dynamic> toJson() => {
    'property_type': propertyType,
    'city': city,
    'location_grouped': locationGrouped,
    'latitude': latitude,
    'longitude': longitude,
    'bedrooms': bedrooms,
    'baths': baths,
    'area_in_marla': areaInMarla,
  };
}
