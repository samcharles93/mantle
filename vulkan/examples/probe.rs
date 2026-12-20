//! Print what the host Vulkan device offers: name, API and driver version,
//! memory heaps and their flags, and the extensions a compute backend cares
//! about. Run it on the device that will execute the kernels.
//!
//! `cargo run --example probe` on a host, or cross-compile for
//! `aarch64-linux-android` and push the binary.

use ash::vk;

fn main() {
    // SAFETY: dynamic loader only; every handle is created and destroyed here.
    unsafe {
        let entry = match ash::Entry::load() {
            Ok(entry) => entry,
            Err(err) => {
                println!("vulkan loader unavailable: {err}");
                return;
            }
        };
        println!(
            "instance version: {:?}",
            entry.try_enumerate_instance_version()
        );

        let app = vk::ApplicationInfo::default()
            .application_name(c"mantle-probe")
            .api_version(vk::API_VERSION_1_1);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        let instance = match entry.create_instance(&info, None) {
            Ok(instance) => instance,
            Err(err) => {
                println!("create_instance failed: {err}");
                return;
            }
        };

        let devices = instance.enumerate_physical_devices().unwrap_or_default();
        if devices.is_empty() {
            println!("no Vulkan physical devices");
            instance.destroy_instance(None);
            return;
        }
        for dev in devices {
            let props = instance.get_physical_device_properties(dev);
            let name = props
                .device_name_as_c_str()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let v = props.api_version;
            println!(
                "\ndevice: {name}\n  type: {:?}\n  api: {}.{}.{}\n  driver: {:#x}\n  vendor: {:#x} device: {:#x}",
                props.device_type,
                vk::api_version_major(v),
                vk::api_version_minor(v),
                vk::api_version_patch(v),
                props.driver_version,
                props.vendor_id,
                props.device_id,
            );

            let mem = instance.get_physical_device_memory_properties(dev);
            println!("  memory types:");
            for i in 0..mem.memory_type_count {
                let t = mem.memory_types[i as usize];
                println!(
                    "    [{i}] heap {} flags {:?}",
                    t.heap_index, t.property_flags
                );
            }
            println!("  memory heaps:");
            for i in 0..mem.memory_heap_count {
                let h = mem.memory_heaps[i as usize];
                println!(
                    "    [{i}] {} MiB flags {:?}",
                    h.size / (1024 * 1024),
                    h.flags
                );
            }

            let wanted = [
                "VK_KHR_shader_integer_dot_product",
                "VK_KHR_16bit_storage",
                "VK_KHR_8bit_storage",
                "VK_KHR_storage_buffer_storage_class",
                "VK_KHR_shader_float16_int8",
                "VK_KHR_cooperative_matrix",
                "VK_EXT_subgroup_size_control",
                "VK_KHR_shader_subgroup_extended_types",
                "VK_EXT_shader_atomic_float",
                "VK_KHR_synchronization2",
                "VK_KHR_buffer_device_address",
            ];
            let ext = instance
                .enumerate_device_extension_properties(dev)
                .unwrap_or_default();
            println!("  extensions of interest:");
            for want in wanted {
                let found = ext.iter().any(|e| {
                    e.extension_name_as_c_str()
                        .map(|n| n.to_string_lossy() == want)
                        .unwrap_or(false)
                });
                println!("    {:<45} {}", want, if found { "yes" } else { "no" });
            }

            let features = instance.get_physical_device_features(dev);
            println!(
                "  shaderInt64 {}, shaderFloat64 {}, robustBufferAccess {}",
                features.shader_int64, features.shader_float64, features.robust_buffer_access,
            );
            let sg = instance.get_physical_device_properties(dev).limits;
            let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
            instance.get_physical_device_properties2(dev, &mut props2);
            println!(
                "  subgroup size {}, stages {:?}, ops {:?}",
                subgroup.subgroup_size, subgroup.supported_stages, subgroup.supported_operations
            );
            println!(
                "  max workgroup {}x{}x{}, {} invocations",
                sg.max_compute_work_group_count[0],
                sg.max_compute_work_group_count[1],
                sg.max_compute_work_group_count[2],
                sg.max_compute_work_group_invocations,
            );
        }

        instance.destroy_instance(None);
    }
}
