import 'package:get/get.dart';

import '../data/property_locations.dart';
import '../models/property_location.dart';

/// Search state of the location picker for one city.
class LocationSearchController extends GetxController {
  LocationSearchController(this.city);

  final String city;
  final query = ''.obs;

  late final List<PropertyLocation> _all =
      propertyLocations.where((l) => l.city == city).toList()..sort((a, b) {
        // Keep "Other" at the end of the list.
        if (a.name == 'Other') return 1;
        if (b.name == 'Other') return -1;
        return a.name.toLowerCase().compareTo(b.name.toLowerCase());
      });

  /// "Other" stays visible so an unlisted area can always be chosen.
  List<PropertyLocation> get matches {
    final text = query.value.trim().toLowerCase();
    return _all
        .where((l) => l.name == 'Other' || l.name.toLowerCase().contains(text))
        .toList();
  }
}
