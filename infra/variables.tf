variable "resource_group_name" {
  description = "Azure resource group name"
  type        = string
  default     = "mlops-rg"
}

variable "location" {
  description = "Azure region"
  type        = string
  default     = "eastus"
}

variable "acr_name" {
  description = "Azure Container Registry name"
  type        = string
}

variable "aks_name" {
  description = "AKS cluster name"
  type        = string
  default     = "mlops-aks"
}

variable "node_vm_size" {
  description = "AKS node VM size (free credit safe)"
  type        = string
  default     = "Standard_B2s"
}
