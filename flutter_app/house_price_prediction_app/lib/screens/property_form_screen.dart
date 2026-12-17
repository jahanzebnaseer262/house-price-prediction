import 'package:flutter/material.dart';
import 'package:get/get.dart';

import '../controllers/property_form_controller.dart';
import '../data/property_options.dart';
import '../utils/validators.dart';
import '../widgets/custom_dropdown.dart';
import '../widgets/custom_text_field.dart';
import '../widgets/loading_widget.dart';
import '../widgets/location_picker_field.dart';

class PropertyFormScreen extends GetView<PropertyFormController> {
  const PropertyFormScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    const gap = SizedBox(height: 14);

    return Scaffold(
      appBar: AppBar(title: const Text('Property Details')),
      body: Stack(
        children: [
          SafeArea(
            child: Obx(
              () => Form(
                key: controller.formKey.value,
                // Not a ListView: off-screen fields must still be validated.
                child: SingleChildScrollView(
                  padding: const EdgeInsets.all(20),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      Obx(
                        () => CustomDropdown(
                          label: 'Property type',
                          icon: Icons.home_work_outlined,
                          items: propertyTypes,
                          value: controller.propertyType.value,
                          onChanged: (v) => controller.propertyType.value = v,
                        ),
                      ),
                      gap,
                      Obx(
                        () => CustomDropdown(
                          label: 'City',
                          icon: Icons.location_city,
                          items: cities,
                          value: controller.city.value,
                          onChanged: controller.selectCity,
                        ),
                      ),
                      gap,
                      Obx(
                        () => LocationPickerField(
                          // A new city starts with an empty location.
                          key: ValueKey(controller.city.value),
                          city: controller.city.value,
                          onChanged: (l) => controller.location.value = l,
                        ),
                      ),
                      Obx(() {
                        final location = controller.location.value;
                        if (location == null) return const SizedBox.shrink();
                        final kind = location.approximate
                            ? 'Approximate area point'
                            : 'Area point';
                        return Padding(
                          padding: const EdgeInsets.fromLTRB(12, 6, 12, 0),
                          child: Text(
                            '$kind: ${location.latitude.toStringAsFixed(4)}, '
                            '${location.longitude.toStringAsFixed(4)}',
                            style: theme.textTheme.bodySmall,
                          ),
                        );
                      }),
                      gap,
                      CustomTextField(
                        controller: controller.bedrooms,
                        label: 'Bedrooms',
                        icon: Icons.bed_outlined,
                        validator: (v) => Validators.wholeNumber(v, 'Bedrooms'),
                      ),
                      gap,
                      CustomTextField(
                        controller: controller.baths,
                        label: 'Bathrooms',
                        icon: Icons.bathtub_outlined,
                        validator: (v) =>
                            Validators.wholeNumber(v, 'Bathrooms'),
                      ),
                      gap,
                      CustomTextField(
                        controller: controller.area,
                        label: 'Property area',
                        icon: Icons.square_foot,
                        suffix: 'Marla',
                        decimal: true,
                        validator: Validators.area,
                      ),
                      const SizedBox(height: 6),
                      Text(
                        '1 Kanal = 20 Marla',
                        style: theme.textTheme.bodySmall,
                      ),
                      const SizedBox(height: 20),
                      Obx(
                        () => FilledButton.icon(
                          onPressed: controller.isLoading.value
                              ? null
                              : controller.submit,
                          icon: const Icon(Icons.sell_outlined),
                          label: const Text('Predict Price'),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
          Obx(
            () => controller.isLoading.value
                ? const Positioned.fill(
                    child: LoadingWidget(message: 'Estimating price...'),
                  )
                : const SizedBox.shrink(),
          ),
        ],
      ),
    );
  }
}
