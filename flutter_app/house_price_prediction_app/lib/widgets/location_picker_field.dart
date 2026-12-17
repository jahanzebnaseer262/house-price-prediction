import 'package:flutter/material.dart';
import 'package:get/get.dart';

import '../controllers/location_search_controller.dart';
import '../models/property_location.dart';
import '../utils/validators.dart';

/// Searchable list of the verified locations in the selected city.
class LocationPickerField extends StatelessWidget {
  const LocationPickerField({
    super.key,
    required this.city,
    required this.onChanged,
  });

  final String? city;
  final ValueChanged<PropertyLocation> onChanged;

  @override
  Widget build(BuildContext context) {
    return FormField<PropertyLocation>(
      validator: (v) => Validators.requiredChoice(v, 'location'),
      builder: (field) {
        final selected = field.value;
        return InkWell(
          borderRadius: BorderRadius.circular(14),
          onTap: city == null
              ? null
              : () async {
                  FocusScope.of(context).unfocus();
                  final picked = await showModalBottomSheet<PropertyLocation>(
                    context: context,
                    isScrollControlled: true,
                    useSafeArea: true,
                    showDragHandle: true,
                    builder: (_) => _LocationSheet(city: city!),
                  );
                  if (picked == null || !field.mounted) return;
                  field.didChange(picked);
                  onChanged(picked);
                },
          child: InputDecorator(
            isEmpty: selected == null,
            decoration: InputDecoration(
              labelText: city == null
                  ? 'Location (select city first)'
                  : 'Location',
              prefixIcon: const Icon(Icons.place_outlined),
              suffixIcon: const Icon(Icons.search),
              errorText: field.errorText,
              enabled: city != null,
            ),
            child: selected == null ? null : Text(selected.label),
          ),
        );
      },
    );
  }
}

class _LocationSheet extends StatelessWidget {
  const _LocationSheet({required this.city});

  final String city;

  @override
  Widget build(BuildContext context) {
    // A fresh controller per sheet, disposed when the sheet closes.
    return GetX<LocationSearchController>(
      global: false,
      init: LocationSearchController(city),
      builder: (controller) {
        final matches = controller.matches;
        return Padding(
          padding: EdgeInsets.only(
            bottom: MediaQuery.viewInsetsOf(context).bottom,
          ),
          child: Column(
            children: [
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 16),
                child: TextField(
                  autofocus: true,
                  decoration: InputDecoration(
                    hintText: 'Search locations in $city',
                    prefixIcon: const Icon(Icons.search),
                  ),
                  onChanged: (text) => controller.query.value = text,
                ),
              ),
              Expanded(
                child: ListView.builder(
                  itemCount: matches.length,
                  itemBuilder: (context, i) => ListTile(
                    title: Text(matches[i].label),
                    onTap: () => Navigator.pop(context, matches[i]),
                  ),
                ),
              ),
            ],
          ),
        );
      },
    );
  }
}
