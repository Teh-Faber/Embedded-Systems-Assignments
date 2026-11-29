// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2026.1 (64-bit)
// Tool Version Limit: 2026.06
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// Copyright 2022-2026 Advanced Micro Devices, Inc. All Rights Reserved.
// 
// ==============================================================
#ifndef __linux__

#include "xstatus.h"
#ifdef SDT
#include "xparameters.h"
#endif
#include "ximu_cnn.h"

extern XImu_cnn_Config XImu_cnn_ConfigTable[];

#ifdef SDT
XImu_cnn_Config *XImu_cnn_LookupConfig(UINTPTR BaseAddress) {
	XImu_cnn_Config *ConfigPtr = NULL;

	int Index;

	for (Index = (u32)0x0; XImu_cnn_ConfigTable[Index].Name != NULL; Index++) {
		if (!BaseAddress || XImu_cnn_ConfigTable[Index].Control_BaseAddress == BaseAddress) {
			ConfigPtr = &XImu_cnn_ConfigTable[Index];
			break;
		}
	}

	return ConfigPtr;
}

int XImu_cnn_Initialize(XImu_cnn *InstancePtr, UINTPTR BaseAddress) {
	XImu_cnn_Config *ConfigPtr;

	Xil_AssertNonvoid(InstancePtr != NULL);

	ConfigPtr = XImu_cnn_LookupConfig(BaseAddress);
	if (ConfigPtr == NULL) {
		InstancePtr->IsReady = 0;
		return (XST_DEVICE_NOT_FOUND);
	}

	return XImu_cnn_CfgInitialize(InstancePtr, ConfigPtr);
}
#else
XImu_cnn_Config *XImu_cnn_LookupConfig(u16 DeviceId) {
	XImu_cnn_Config *ConfigPtr = NULL;

	int Index;

	for (Index = 0; Index < XPAR_XIMU_CNN_NUM_INSTANCES; Index++) {
		if (XImu_cnn_ConfigTable[Index].DeviceId == DeviceId) {
			ConfigPtr = &XImu_cnn_ConfigTable[Index];
			break;
		}
	}

	return ConfigPtr;
}

int XImu_cnn_Initialize(XImu_cnn *InstancePtr, u16 DeviceId) {
	XImu_cnn_Config *ConfigPtr;

	Xil_AssertNonvoid(InstancePtr != NULL);

	ConfigPtr = XImu_cnn_LookupConfig(DeviceId);
	if (ConfigPtr == NULL) {
		InstancePtr->IsReady = 0;
		return (XST_DEVICE_NOT_FOUND);
	}

	return XImu_cnn_CfgInitialize(InstancePtr, ConfigPtr);
}
#endif

#endif

