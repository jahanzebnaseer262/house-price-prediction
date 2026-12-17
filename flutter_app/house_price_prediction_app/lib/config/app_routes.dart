import 'package:get/get.dart';

import '../controllers/home_controller.dart';
import '../controllers/property_form_controller.dart';
import '../screens/home_screen.dart';
import '../screens/prediction_result_screen.dart';
import '../screens/property_form_screen.dart';

/// Route names, screens, and the controller each screen needs.
/// GetX creates a controller on first use and disposes it with its route.
class AppRoutes {
  static const String home = '/';
  static const String form = '/property';
  static const String result = '/result';

  static final List<GetPage<dynamic>> pages = [
    GetPage(
      name: home,
      page: () => const HomeScreen(),
      binding: BindingsBuilder(() => Get.lazyPut(() => HomeController())),
    ),
    GetPage(
      name: form,
      page: () => const PropertyFormScreen(),
      binding: BindingsBuilder(
        () => Get.lazyPut(() => PropertyFormController()),
      ),
    ),
    GetPage(name: result, page: () => const PredictionResultScreen()),
  ];
}
