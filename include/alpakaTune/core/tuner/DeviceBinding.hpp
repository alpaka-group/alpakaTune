// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/core/TunerInfo.hpp"
#include "alpakaTune/core/timing/KernelTimer.hpp"
#include "alpakaTune/core/tuner/TuningContext.hpp"

#include <alpaka/alpaka.hpp>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace alpakaTune::detail
{
    template<typename T_Device, bool T_enabled>
    struct MeasurementTimerStorage
    {
    };

    template<typename T_Device>
    struct MeasurementTimerStorage<T_Device, true>
    {
        std::optional<timing::KernelTimer<T_Device>> timer;
    };

    template<>
    struct MeasurementTimerStorage<UnboundDevice, true>
    {
    };

    /** @brief The tuning context of a tuner and the device its candidates are validated and timed on.
     *
     * A context with a device argument binds the tuner to that device. Without one, the tuner follows the
     * device of the queue it is enqueued on.
     *
     * @tparam T_timed Whether the tuner times its launches itself, that is, uses no custom metric.
     */
    template<typename T_Context, bool T_timed>
    class DeviceBinding
    {
    public:
        using Device = typename T_Context::DeviceType;
        static constexpr bool bound = T_Context::hasDevice;

        explicit DeviceBinding(T_Context context) : m_context(std::move(context))
        {
        }

        /** makeTuner's context arguments; a different context requires a new tuner. */
        [[nodiscard]] auto context() const noexcept -> T_Context const&
        {
            return m_context;
        }

        /** @brief Check or record the device that a queue contributes.
         *
         * A device-bound tuner rejects queues of other devices. An unbound tuner
         * records the first queue's device; it validates the shared candidate space
         * against that device and launches on whichever device each queue uses.
         *
         * @return Whether the device that validates candidates changed.
         */
        template<typename T_Queue>
        auto bind(T_Queue const& queue) -> bool
        {
            if constexpr(bound)
            {
                if(!(queue.getDevice() == m_context.getDevice()))
                    throw std::invalid_argument{"The queue device does not match this tuner's device."};
                return false;
            }
            else
            {
                // An unbound context follows the device of the current queue, so
                // candidate legality and device features never use another device's
                // limits. The queue type, and with it the device type, is fixed by the
                // first enqueue; only a device change refreshes the cached properties.
                using QueueDevice = std::remove_cvref_t<decltype(queue.getDevice())>;
                if(m_unboundDevice && *static_cast<QueueDevice const*>(m_unboundDevice.get()) == queue.getDevice())
                    return false;
                auto device = std::make_shared<QueueDevice const>(queue.getDevice());
                m_unboundDeviceProperties = device->getDeviceProperties();
                if constexpr(T_timed)
                    m_unboundMeasurementSource = timing::KernelTimer<QueueDevice>::measurementSource();
                m_unboundDevice = std::move(device);
                return true;
            }
        }

        /** @brief Device that validates the candidate space of this context. */
        template<typename T_Queue>
        [[nodiscard]] auto device() const -> decltype(auto)
        {
            if constexpr(bound)
            {
                return m_context.getDevice();
            }
            else
            {
                using QueueDevice = std::remove_cvref_t<decltype(std::declval<T_Queue const&>().getDevice())>;
                if(!m_unboundDevice)
                    throw std::logic_error{"An unbound tuner takes its device from the current queue."};
                return *static_cast<QueueDevice const*>(m_unboundDevice.get());
            }
        }

        [[nodiscard]] auto properties() const -> alpaka::onHost::DeviceProperties
        {
            if constexpr(bound)
            {
                return m_context.getDevice().getDeviceProperties();
            }
            else
            {
                if(!m_unboundDeviceProperties)
                    throw std::logic_error{"An unbound tuner takes its device from the current queue."};
                return *m_unboundDeviceProperties;
            }
        }

        /** Identity name of the bound device, or "unbound". */
        [[nodiscard]] auto name() const -> std::string
        {
            if constexpr(bound)
                return identityName(m_context.getDevice());
            else
                return "unbound";
        }

        /** @brief Timing clock, absent when the application owns measurement. */
        [[nodiscard]] auto measurementSource() const noexcept -> std::optional<RuntimeMeasurementSource>
        {
            if constexpr(!T_timed)
                return std::nullopt;
            else if constexpr(bound)
                return timing::KernelTimer<Device>::measurementSource();
            else
                return m_unboundMeasurementSource;
        }

        /** @brief Time one launch on @p queue in seconds. */
        template<typename T_Queue, typename T_Launch>
        [[nodiscard]] auto measure(T_Queue const& queue, T_Launch&& launch) -> double requires T_timed
        {
            if constexpr(bound)
            {
                if(!m_timer.timer)
                {
                    auto device = m_context.getDevice();
                    m_timer.timer.emplace(device);
                }
                return m_timer.timer->measure(queue, std::forward<T_Launch>(launch));
            }
            else
            {
                // Devices of an unbound tuner may change between launches.
                auto device = queue.getDevice();
                auto timer = timing::KernelTimer<ALPAKA_TYPEOF(device)>{device};
                return timer.measure(queue, std::forward<T_Launch>(launch));
            }
        }

    private:
        T_Context const m_context;
        MeasurementTimerStorage<Device, T_timed> m_timer;
        /** First queue device of an unbound tuner; empty for a device-bound one. */
        std::shared_ptr<void const> m_unboundDevice;
        std::optional<alpaka::onHost::DeviceProperties> m_unboundDeviceProperties;
        std::optional<RuntimeMeasurementSource> m_unboundMeasurementSource;
    };
} // namespace alpakaTune::detail
